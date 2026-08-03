from __future__ import annotations

import os
import queue
import re
import threading
import traceback
from pathlib import Path
from tkinter import BooleanVar, DoubleVar, StringVar, Tk, filedialog, messagebox
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from typing import Callable

from . import __version__
from .latest_backend import analyze_minimum_cover, process_minimum_cover
from .models import (
    MODE_REGULARIZED,
    OPTIMIZATION_PROFILE_BALANCED,
    OPTIMIZATION_PROFILE_EXTREME,
    OPTIMIZATION_PROFILE_FAST,
    DatasetSummary,
    FeatureReport,
    ProcessResult,
    RuleConfig,
    optimization_profile_settings,
)


PRESETS: dict[str, tuple[float, float, float] | None] = {
    "规则 1｜最短边/宽度 ≥ 5 km，面积 ≥ 25 km²": (5.0, 5.0, 25.0),
    "规则 2｜最短边/宽度 ≥ 3 km，面积 ≥ 25 km²": (3.0, 3.0, 25.0),
    "规则 3｜仅面积 ≥ 300 km²": (0.0, 0.0, 300.0),
    "扩展｜最短边/宽度 ≥ 5 km，面积 ≥ 50 km²": (5.0, 5.0, 50.0),
    "扩展｜最短边/宽度 ≥ 8 km，面积 ≥ 100 km²": (8.0, 8.0, 100.0),
    "自定义｜输入最短边、宽度和面积": None,
}

MODE_LABELS = {
    "硬覆盖最小冗余（最新版）": MODE_REGULARIZED,
}

MODE_HELP = {
    MODE_REGULARIZED: "完整覆盖原范围，并同时满足最短边、最小宽度、面积、内角和四顶点约束；只接受采购总面积更小的融合结果。",
}

PERFORMANCE_WORKERS = {
    "自动（最新版确定性搜索）": 0,
}

OPTIMIZATION_PROFILES = {
    "均衡搜索（推荐，日常采购）": (
        OPTIMIZATION_PROFILE_BALANCED
    ),
    "快速搜索（最快，面积可能略大）": (
        OPTIMIZATION_PROFILE_FAST
    ),
    "深度搜索（候选更多，耗时更长）": (
        OPTIMIZATION_PROFILE_EXTREME
    ),
}


class _OverallProgressTracker:
    """Convert nested optimizer callbacks into one monotonic percentage."""

    _DEEP_PATTERN = re.compile(
        r"深度缩面第\s*(\d+)/(\d+)\s*轮"
    )
    _PARALLEL_PATH_PATTERN = re.compile(
        r"并行优化路径\s*(\d+)/(\d+)：(.+)"
    )
    _PATH_DONE_PATTERN = re.compile(
        r"分区路径\s*(\d+)/(\d+)\s*(?:完成|已淘汰)"
    )
    _MULTI_START_PATTERN = re.compile(
        r"融合多起点\s*(\d+)/(\d+)"
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.value = 0.0
        self.path_total = 0
        self.path_labels: dict[str, int] = {}
        self.path_fractions: dict[int, float] = {}
        self.current_strategy: int | None = None

    @staticmethod
    def _ratio(current: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return max(0.0, min(1.0, current / total))

    def _set_target(self, target: float) -> float:
        self.value = max(self.value, min(99.0, target))
        return self.value

    def _paths_target(self) -> float:
        if self.path_total <= 0:
            return 42.0
        completed = sum(
            self.path_fractions.get(index, 0.0)
            for index in range(1, self.path_total + 1)
        )
        return 42.0 + 50.0 * completed / self.path_total

    def update(
        self,
        current: int,
        total: int,
        message: str,
    ) -> float:
        ratio = self._ratio(current, total)

        if message.startswith("硬覆盖｜"):
            return self._set_target(100.0 * ratio)

        if "处理完成" in message:
            return self._set_target(99.0)
        if "确定性任务复用" in message:
            return self._set_target(99.0)
        if "正在写入" in message:
            return self._set_target(97.0)
        if (
            "已按最终采购总面积选择" in message
            or "已选择" in message
            and "深度缩面" in message
        ):
            return self._set_target(95.0)

        path_start = self._PARALLEL_PATH_PATTERN.search(message)
        if path_start:
            path_number = int(path_start.group(1))
            self.path_total = max(
                self.path_total,
                int(path_start.group(2)),
            )
            self.path_labels[path_start.group(3)] = path_number
            self.path_fractions.setdefault(path_number, 0.0)
            return self._set_target(self._paths_target())

        path_done = self._PATH_DONE_PATTERN.search(message)
        if path_done:
            path_number = int(path_done.group(1))
            self.path_total = max(
                self.path_total,
                int(path_done.group(2)),
            )
            self.path_fractions[path_number] = 1.0
            return self._set_target(self._paths_target())

        multi_start = self._MULTI_START_PATTERN.search(message)
        if multi_start:
            strategy = int(multi_start.group(1))
            self.path_total = max(
                self.path_total,
                int(multi_start.group(2)),
            )
            self.current_strategy = strategy
            self.path_fractions.setdefault(strategy, 0.0)
            if "完成" in message or "已淘汰" in message:
                self.path_fractions[strategy] = 1.0
            return self._set_target(self._paths_target())

        deep = self._DEEP_PATTERN.search(message)
        if deep:
            round_number = int(deep.group(1))
            round_total = max(1, int(deep.group(2)))
            fraction = min(
                1.0,
                ((round_number - 1) + ratio) / round_total,
            )
            path_label = message.split("｜", 1)[0]
            path_number = self.path_labels.get(path_label)
            if path_number is None:
                path_number = self.current_strategy
            if path_number is not None and self.path_total:
                self.path_fractions[path_number] = max(
                    self.path_fractions.get(path_number, 0.0),
                    fraction,
                )
                return self._set_target(self._paths_target())
            return self._set_target(42.0 + 50.0 * fraction)

        if "严格等边基线计算" in message or "分片基线" in message:
            return self._set_target(3.0 + 17.0 * ratio)
        if "点集融合组合计算" in message or "点集全局融合" in message:
            return self._set_target(20.0 + 22.0 * ratio)
        if "局部分区预缩面计算" in message:
            return self._set_target(20.0 + 10.0 * ratio)
        if (
            "多边形分区组合计算" in message
            or "多边形局部全局分区" in message
        ):
            return self._set_target(30.0 + 12.0 * ratio)
        if "融合候选计算" in message or "已评估" in message:
            return self._set_target(22.0 + 20.0 * ratio)
        if "严格重链计算" in message or "正在将宽松分组严格重链" in message:
            return self._set_target(36.0 + 6.0 * ratio)
        if "已完成局部集合划分的单面公平预缩面" in message:
            return self._set_target(30.0)
        if "加速调度" in message or "省电调度" in message:
            return self._set_target(1.0)
        return self._set_target(max(1.0, self.value))

    def complete(self) -> float:
        self.value = 100.0
        return self.value


class VectorRuleApp:
    def __init__(self, root: Tk):
        self.root = root
        self.root.title(f"矢量范围规则修改工具 v{__version__}")
        self.root.geometry("1180x860")
        self.root.minsize(1040, 780)
        self.root.configure(bg="#F3F6FA")

        self.events: queue.Queue[tuple] = queue.Queue()
        self.busy = False
        self.pending_success: Callable[[object], None] | None = None
        self.last_output: Path | None = None

        self.input_var = StringVar()
        self.output_var = StringVar()
        self.output_mode_var = StringVar(value="new")
        self.preset_var = StringVar(value=next(iter(PRESETS)))
        self.mode_var = StringVar(value=next(iter(MODE_LABELS)))
        self.min_side_var = StringVar(value="5")
        self.min_width_var = StringVar(value="5")
        self.min_area_var = StringVar(value="25")
        self.min_angle_var = StringVar(value="60")
        self.coverage_guard_var = StringVar(value="5")
        self.extra_buffer_var = StringVar(value="0")
        self.merge_var = BooleanVar(value=True)
        self.merge_distance_var = StringVar(value="5")
        self.performance_var = StringVar(
            value=next(iter(PERFORMANCE_WORKERS))
        )
        self.optimization_var = StringVar(
            value=next(iter(OPTIMIZATION_PROFILES))
        )
        self.merge_only_small_var = BooleanVar(value=False)
        self.only_noncompliant_var = BooleanVar(value=True)
        self.repair_var = BooleanVar(value=True)
        self.audit_fields_var = BooleanVar(value=True)
        self.update_area_var = BooleanVar(value=True)
        self.report_var = BooleanVar(value=True)
        self.progress_var = DoubleVar(value=0)
        self.progress_text_var = StringVar(value="0.00%")
        self.progress_stage_var = StringVar(value="处理进度")
        self.status_var = StringVar(value="就绪：请选择输入矢量")
        self.feature_var = StringVar(value="--")
        self.crs_var = StringVar(value="--")
        self.area_var = StringVar(value="--")
        self.noncompliant_var = StringVar(value="--")
        self.mode_help_var = StringVar(value=MODE_HELP[MODE_REGULARIZED])
        self.progress_kind = "analysis"
        self.overall_progress = _OverallProgressTracker()
        self.last_progress_log_message = ""
        self.last_progress_log_percentage = -10.0

        self._configure_style()
        self._build_ui()
        self.root.after(100, self._poll_events)
        self._center_window()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            # The clam theme renders selected checkboxes with an X on Windows.
            # Vista uses the native square-with-checkmark indicator requested by
            # users and still accepts the surrounding card/font styling below.
            preferred_theme = "vista" if "vista" in style.theme_names() else "clam"
            style.theme_use(preferred_theme)
        except tk.TclError:
            pass
        style.configure("TFrame", background="#F3F6FA")
        style.configure("Card.TFrame", background="#FFFFFF")
        style.configure("TLabel", background="#F3F6FA", foreground="#24324A", font=("Microsoft YaHei UI", 9))
        style.configure("Card.TLabel", background="#FFFFFF", foreground="#24324A", font=("Microsoft YaHei UI", 9))
        style.configure("Muted.Card.TLabel", background="#FFFFFF", foreground="#68768D", font=("Microsoft YaHei UI", 8))
        style.configure("Metric.Card.TLabel", background="#FFFFFF", foreground="#17365D", font=("Microsoft YaHei UI", 13, "bold"))
        style.configure("TLabelframe", background="#FFFFFF", bordercolor="#DCE4EF", relief="solid")
        style.configure("TLabelframe.Label", background="#FFFFFF", foreground="#1F3A5F", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("TCheckbutton", background="#FFFFFF", font=("Microsoft YaHei UI", 9))
        style.configure("TRadiobutton", background="#FFFFFF", font=("Microsoft YaHei UI", 9))
        style.configure("TButton", font=("Microsoft YaHei UI", 9), padding=(10, 6))
        style.configure("Accent.TButton", background="#1769AA", foreground="#FFFFFF", bordercolor="#1769AA", font=("Microsoft YaHei UI", 10, "bold"), padding=(16, 8))
        style.map("Accent.TButton", background=[("active", "#12558A"), ("disabled", "#A8B7C8")])
        style.configure("Treeview", rowheight=28, font=("Microsoft YaHei UI", 8), background="#FFFFFF", fieldbackground="#FFFFFF")
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 8, "bold"), background="#EAF0F7", foreground="#28415F")
        style.configure(
            "Prominent.Horizontal.TProgressbar",
            background="#39B96E",
            troughcolor="#DCE7F2",
            thickness=18,
        )

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#123B63", height=78)
        header.pack(fill="x")
        header.pack_propagate(False)
        progress_panel = tk.Frame(
            header,
            bg="#123B63",
            width=350,
        )
        progress_panel.pack(
            side="right",
            fill="y",
            padx=(12, 24),
            pady=(7, 5),
        )
        progress_panel.columnconfigure(0, weight=1)
        tk.Label(
            progress_panel,
            textvariable=self.progress_stage_var,
            bg="#123B63",
            fg="#CFE4F6",
            font=("Microsoft YaHei UI", 8),
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            progress_panel,
            textvariable=self.progress_text_var,
            bg="#123B63",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 10, "bold"),
        ).grid(row=0, column=1, sticky="e", padx=(8, 0))
        self.progress = ttk.Progressbar(
            progress_panel,
            variable=self.progress_var,
            maximum=100,
            length=335,
            style="Prominent.Horizontal.TProgressbar",
        )
        self.progress.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(2, 0),
        )

        title_panel = tk.Frame(header, bg="#123B63")
        title_panel.pack(
            side="left",
            fill="both",
            expand=True,
        )
        tk.Label(title_panel, text="矢量范围规则修改工具", bg="#123B63", fg="white", font=("Microsoft YaHei UI", 17, "bold")).pack(anchor="w", padx=24, pady=(10, 0))
        tk.Label(title_panel, text="点/线/面硬覆盖 · 最短边与最小宽度 · 面积/角度质检 · 最小冗余 · 自动备份", bg="#123B63", fg="#CFE4F6", font=("Microsoft YaHei UI", 9)).pack(anchor="w", padx=25, pady=(1, 7))

        body = ttk.Frame(self.root, padding=(14, 10))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0, minsize=440)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body, style="Card.TFrame", padding=10)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        self._build_input_section(left)
        self._build_rule_section(left)
        self._build_output_section(left)
        self._build_action_section(left)
        self._build_results_section(right)

    def _build_input_section(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text=" 1. 输入数据 ", padding=(10, 8))
        frame.grid(row=0, column=0, sticky="ew", pady=(0, 7))
        frame.columnconfigure(0, weight=1)
        self.input_entry = ttk.Entry(frame, textvariable=self.input_var)
        self.input_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(frame, text="选择文件", command=self._browse_input).grid(row=0, column=1)
        ttk.Label(frame, text="支持点/线/面 Shapefile、GeoJSON 和 KML；统一输出多边形", style="Muted.Card.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

    def _build_rule_section(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text=" 2. 选择规则 ", padding=(10, 8))
        frame.grid(row=1, column=0, sticky="ew", pady=(0, 7))
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="预设规则", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
        preset = ttk.Combobox(frame, textvariable=self.preset_var, state="readonly", values=list(PRESETS), width=34)
        preset.grid(row=0, column=1, columnspan=3, sticky="ew", pady=3)
        preset.bind("<<ComboboxSelected>>", self._on_preset)

        ttk.Label(frame, text="修改方式", style="Card.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        mode = ttk.Combobox(frame, textvariable=self.mode_var, state="readonly", values=list(MODE_LABELS), width=34)
        mode.grid(row=1, column=1, columnspan=3, sticky="ew", pady=3)
        mode.bind("<<ComboboxSelected>>", self._on_mode)

        ttk.Label(frame, text="最短边", style="Card.TLabel").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(frame, textvariable=self.min_side_var, width=10).grid(row=2, column=1, sticky="ew", pady=3)
        ttk.Label(frame, text="km（0=不限制）", style="Card.TLabel").grid(row=2, column=2, columnspan=2, sticky="w", padx=(5, 12))

        ttk.Label(frame, text="最小宽度", style="Card.TLabel").grid(row=3, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(frame, textvariable=self.min_width_var, width=10).grid(row=3, column=1, sticky="ew", pady=3)
        ttk.Label(frame, text="km（0=不限制）", style="Card.TLabel").grid(row=3, column=2, columnspan=2, sticky="w", padx=(5, 12))

        ttk.Label(frame, text="最小面积", style="Card.TLabel").grid(row=4, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(frame, textvariable=self.min_area_var, width=10).grid(row=4, column=1, sticky="ew", pady=3)
        ttk.Label(frame, text="km²", style="Card.TLabel").grid(row=4, column=2, sticky="w", padx=(5, 12))

        ttk.Label(frame, text="角度 / 覆盖保险", style="Card.TLabel").grid(row=5, column=0, sticky="w", padx=(0, 8), pady=3)
        safety = ttk.Frame(frame, style="Card.TFrame")
        safety.grid(row=5, column=1, columnspan=3, sticky="ew", pady=3)
        ttk.Entry(safety, textvariable=self.min_angle_var, width=7).pack(side="left")
        ttk.Label(safety, text="° 最小内角   ", style="Card.TLabel").pack(side="left", padx=(5, 8))
        ttk.Entry(safety, textvariable=self.coverage_guard_var, width=7).pack(side="left")
        ttk.Label(safety, text="m 覆盖保险", style="Card.TLabel").pack(side="left", padx=(5, 0))

        ttk.Label(frame, text="融合距离", style="Card.TLabel").grid(row=6, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(frame, textvariable=self.merge_distance_var, width=10).grid(row=6, column=1, sticky="ew", pady=3)
        ttk.Label(frame, text="km（建议 5–8）", style="Card.TLabel").grid(row=6, column=2, columnspan=2, sticky="w", padx=(5, 0))

        ttk.Label(frame, text="计算性能", style="Card.TLabel").grid(row=7, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Combobox(
            frame,
            textvariable=self.performance_var,
            state="readonly",
            values=list(PERFORMANCE_WORKERS),
            width=25,
        ).grid(row=7, column=1, columnspan=3, sticky="ew", pady=3)

        ttk.Label(frame, text="优化强度", style="Card.TLabel").grid(row=8, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Combobox(
            frame,
            textvariable=self.optimization_var,
            state="readonly",
            values=list(OPTIMIZATION_PROFILES),
            width=25,
        ).grid(row=8, column=1, columnspan=3, sticky="ew", pady=3)

        ttk.Label(frame, textvariable=self.mode_help_var, style="Muted.Card.TLabel", wraplength=385, justify="left").grid(row=9, column=0, columnspan=4, sticky="ew", pady=(4, 3))
        ttk.Checkbutton(frame, text="融合相交或距离阈值内的范围", variable=self.merge_var).grid(row=10, column=0, columnspan=4, sticky="w")
        ttk.Checkbutton(frame, text="仅融合原面积未达标的小范围", variable=self.merge_only_small_var).grid(row=11, column=0, columnspan=4, sticky="w")
        ttk.Checkbutton(frame, text="自动修复无效几何", variable=self.repair_var).grid(row=12, column=0, columnspan=4, sticky="w")

    def _build_output_section(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text=" 3. 输出与安全选项 ", padding=(10, 8))
        frame.grid(row=2, column=0, sticky="ew", pady=(0, 7))
        frame.columnconfigure(0, weight=1)
        radios = ttk.Frame(frame, style="Card.TFrame")
        radios.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Radiobutton(radios, text="另存为新文件", variable=self.output_mode_var, value="new", command=self._sync_output_state).pack(side="left")
        ttk.Radiobutton(radios, text="覆盖原文件（强制备份）", variable=self.output_mode_var, value="overwrite", command=self._sync_output_state).pack(side="left", padx=(14, 0))

        self.output_entry = ttk.Entry(frame, textvariable=self.output_var)
        self.output_entry.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(6, 5))
        self.output_button = ttk.Button(frame, text="选择位置", command=self._browse_output)
        self.output_button.grid(row=1, column=1, pady=(6, 5))

        ttk.Checkbutton(frame, text="写入面积、最短边、宽度、角度、来源等 MC_* 质检字段", variable=self.audit_fields_var).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="生成质检 CSV/JSON 和覆盖效果 PNG", variable=self.report_var).grid(row=3, column=0, columnspan=2, sticky="w")

    def _build_action_section(self, parent: ttk.Frame) -> None:
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.grid(row=3, column=0, sticky="ew")
        frame.columnconfigure(1, weight=1)
        self.analyze_button = ttk.Button(frame, text="检查数据", command=self._start_analysis)
        self.analyze_button.grid(row=0, column=0, sticky="ew", padx=(0, 7))
        self.process_button = tk.Button(
            frame,
            text="开始处理",
            command=self._start_processing,
            bg="#1769AA",
            fg="#FFFFFF",
            activebackground="#12558A",
            activeforeground="#FFFFFF",
            disabledforeground="#D7E0EA",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            font=("Microsoft YaHei UI", 10, "bold"),
            padx=16,
            pady=7,
            cursor="hand2",
        )
        self.process_button.grid(row=0, column=1, sticky="ew", padx=(0, 7))
        ttk.Button(frame, text="规则说明", command=self._show_help).grid(row=0, column=2, sticky="ew")

    def _build_results_section(self, parent: ttk.Frame) -> None:
        metrics = ttk.Frame(parent)
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for index in range(4):
            metrics.columnconfigure(index, weight=1)
        self._metric_card(metrics, 0, "输入 / 输出要素", self.feature_var)
        self._metric_card(metrics, 1, "坐标系", self.crs_var)
        self._metric_card(metrics, 2, "面积范围", self.area_var)
        self._metric_card(metrics, 3, "不达标", self.noncompliant_var)

        table_card = ttk.LabelFrame(parent, text=" 要素质检结果 ", padding=8)
        table_card.grid(row=2, column=0, sticky="nsew", pady=(0, 9))
        table_card.rowconfigure(0, weight=1)
        table_card.columnconfigure(0, weight=1)
        columns = (
            "index",
            "status",
            "before_area",
            "after_area",
            "before_edge",
            "after_edge",
            "vertices",
            "corners",
        )
        self.tree = ttk.Treeview(table_card, columns=columns, show="headings", selectmode="browse")
        headings = {
            "index": "来源序号",
            "status": "状态",
            "before_area": "原面积 km²",
            "after_area": "新面积 km²",
            "before_edge": "原最短边 km",
            "after_edge": "新最短边 km",
            "vertices": "新间距范围 km",
            "corners": "有效转角",
        }
        widths = {
            "index": 78,
            "status": 72,
            "before_area": 92,
            "after_area": 92,
            "before_edge": 100,
            "after_edge": 100,
            "vertices": 110,
            "corners": 72,
        }
        for name in columns:
            self.tree.heading(name, text=headings[name])
            self.tree.column(name, width=widths[name], minwidth=45, anchor="center", stretch=True)
        scroll = ttk.Scrollbar(table_card, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.tag_configure("changed", background="#EAF7EE")
        self.tree.tag_configure("warning", background="#FFF5E5")

        log_card = ttk.LabelFrame(parent, text=" 运行日志 ", padding=7)
        log_card.grid(row=3, column=0, sticky="ew")
        log_card.columnconfigure(0, weight=1)
        self.log = ScrolledText(log_card, height=8, wrap="word", font=("Consolas", 8), background="#F9FBFD", foreground="#33465D", relief="flat")
        self.log.grid(row=0, column=0, sticky="ew")
        buttons = ttk.Frame(log_card, style="Card.TFrame")
        buttons.grid(row=1, column=0, sticky="e", pady=(5, 0))
        ttk.Button(buttons, text="清空日志", command=lambda: self.log.delete("1.0", "end")).pack(side="left")
        ttk.Button(buttons, text="打开输出目录", command=self._open_output_folder).pack(side="left", padx=(6, 0))

    def _metric_card(self, parent: ttk.Frame, column: int, title: str, value_var: StringVar) -> None:
        card = ttk.Frame(parent, style="Card.TFrame", padding=(10, 8))
        card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 4, 0 if column == 3 else 4))
        ttk.Label(card, text=title, style="Muted.Card.TLabel").pack(anchor="w")
        ttk.Label(card, textvariable=value_var, style="Metric.Card.TLabel", wraplength=145).pack(anchor="w", pady=(2, 0))

    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="选择点、线或面矢量",
            filetypes=[("支持的矢量", "*.shp *.geojson *.json *.kml"), ("Shapefile", "*.shp"), ("GeoJSON", "*.geojson *.json"), ("KML", "*.kml"), ("所有文件", "*.*")],
        )
        if path:
            self.input_var.set(path)
            source = Path(path)
            suffix = ".shp" if source.suffix.lower() in {".shp", ".kml"} else ".geojson"
            self.output_var.set(str(source.with_name(f"{source.stem}_modified{suffix}")))
            self.status_var.set("已选择输入，可先点击“检查数据”")
            self._append_log(f"输入: {path}")

    def _browse_output(self) -> None:
        input_path = Path(self.input_var.get().strip()) if self.input_var.get().strip() else Path.cwd() / "output.shp"
        initial = Path(self.output_var.get().strip()) if self.output_var.get().strip() else input_path.with_name(f"{input_path.stem}_modified{input_path.suffix}")
        path = filedialog.asksaveasfilename(
            title="选择输出位置",
            initialdir=str(initial.parent),
            initialfile=initial.name,
            defaultextension=".shp",
            filetypes=[("Shapefile", "*.shp"), ("GeoJSON", "*.geojson")],
        )
        if path:
            self.output_var.set(path)

    def _on_preset(self, _event: object | None = None) -> None:
        values = PRESETS[self.preset_var.get()]
        if values is not None:
            self.min_side_var.set(f"{values[0]:g}")
            self.min_width_var.set(f"{values[1]:g}")
            self.min_area_var.set(f"{values[2]:g}")
            self.merge_var.set(True)

    def _on_mode(self, _event: object | None = None) -> None:
        self.mode_help_var.set(MODE_HELP[MODE_LABELS[self.mode_var.get()]])

    def _sync_output_state(self) -> None:
        state = "normal" if self.output_mode_var.get() == "new" else "disabled"
        self.output_entry.configure(state=state)
        self.output_button.configure(state=state)

    def _rule(self) -> RuleConfig:
        try:
            side = float(self.min_side_var.get().strip() or "0")
            width = float(self.min_width_var.get().strip() or "0")
            area = float(self.min_area_var.get().strip() or "0")
            angle = float(self.min_angle_var.get().strip() or "60")
            coverage_guard = float(
                self.coverage_guard_var.get().strip() or "0"
            )
            merge_distance = float(self.merge_distance_var.get().strip() or "0")
        except ValueError as exc:
            raise ValueError("最短边、宽度、面积、角度、覆盖保险和融合距离必须填写数字") from exc
        optimization_label = self.optimization_var.get()
        optimization = optimization_profile_settings(
            OPTIMIZATION_PROFILES[optimization_label]
        )
        rule = RuleConfig(
            min_side_km=side,
            min_width_km=width,
            min_area_km2=area,
            min_angle_deg=angle,
            coverage_guard_m=coverage_guard,
            mode=MODE_LABELS[self.mode_var.get()],
            only_noncompliant=False,
            repair_invalid=self.repair_var.get(),
            add_audit_fields=self.audit_fields_var.get(),
            update_matching_area_fields=False,
            merge_nearby=self.merge_var.get(),
            merge_distance_km=merge_distance,
            merge_only_small=self.merge_only_small_var.get(),
            deep_optimize=bool(
                optimization["deep_optimize"]
            ),
            deep_top_count=int(
                optimization["deep_top_count"]
            ),
            deep_anneal_iterations=int(
                optimization["deep_anneal_iterations"]
            ),
            deep_rounds=int(
                optimization["deep_rounds"]
            ),
            optimization_path_limit=int(
                optimization["optimization_path_limit"]
            ),
            deep_stagnation_patience=int(
                optimization["deep_stagnation_patience"]
            ),
            maximum_fusion_rounds=int(
                optimization["maximum_fusion_rounds"]
            ),
            maximum_fusion_candidates_per_round=int(
                optimization[
                    "maximum_fusion_candidates_per_round"
                ]
            ),
            maximum_fusion_candidate_vertices=int(
                optimization[
                    "maximum_fusion_candidate_vertices"
                ]
            ),
            cover_search_level=int(
                optimization["cover_search_level"]
            ),
            maximum_workers=PERFORMANCE_WORKERS[
                self.performance_var.get()
            ],
        )
        rule.validate()
        return rule

    def _input_path(self) -> Path:
        raw = self.input_var.get().strip().strip('"')
        if not raw:
            raise ValueError("请先选择输入矢量")
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"找不到输入文件: {path}")
        return path

    def _output_path(self, input_path: Path) -> Path:
        if self.output_mode_var.get() == "overwrite":
            if input_path.suffix.lower() == ".kml":
                raise ValueError("KML 输入需输出为 Shapefile 或 GeoJSON，不能覆盖为 KML")
            return input_path
        raw = self.output_var.get().strip().strip('"')
        if not raw:
            raise ValueError("请设置输出文件")
        output = Path(raw).expanduser().resolve()
        if output.suffix.lower() not in {".shp", ".geojson", ".json"}:
            raise ValueError("输出扩展名必须是 .shp 或 .geojson")
        return output

    def _start_analysis(self) -> None:
        try:
            input_path = self._input_path()
            rule = self._rule()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc), parent=self.root)
            return
        self._append_log(f"开始检查: {input_path}")
        self._run_async(
            lambda: analyze_minimum_cover(
                input_path,
                rule,
                self._progress_callback,
            ),
            self._analysis_done,
            progress_kind="analysis",
        )

    def _start_processing(self) -> None:
        try:
            input_path = self._input_path()
            output_path = self._output_path(input_path)
            rule = self._rule()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc), parent=self.root)
            return

        if output_path == input_path:
            confirmed = messagebox.askyesno(
                "确认覆盖",
                "将覆盖原矢量。\n\n软件会在同目录创建带时间戳的完整备份，然后再替换数据。是否继续？",
                parent=self.root,
            )
            if not confirmed:
                return
        elif output_path.exists():
            confirmed = messagebox.askyesno(
                "输出已存在",
                f"{output_path.name} 已存在。\n旧文件会先自动备份，是否继续？",
                parent=self.root,
            )
            if not confirmed:
                return

        self._append_log(f"开始处理: {input_path}")
        merge_text = f"，融合距离≤{rule.merge_distance_km:g} km" if rule.merge_nearby else "，不融合"
        self._append_log(
            f"规则: 最短边≥{rule.min_side_km:g} km，"
            f"最小宽度≥{rule.min_width_km or 0:g} km，"
            f"面积≥{rule.min_area_km2:g} km²，内角≥{rule.min_angle_deg:g}°，"
            f"覆盖保险={rule.coverage_guard_m:g} m{merge_text}，"
            f"优化={self.optimization_var.get()}"
        )
        self._run_async(
            lambda: process_minimum_cover(input_path, output_path, rule, self.report_var.get(), self._progress_callback),
            self._processing_done,
            progress_kind="processing",
        )

    def _run_async(
        self,
        worker: Callable[[], object],
        success: Callable[[object], None],
        *,
        progress_kind: str,
    ) -> None:
        if self.busy:
            return
        self.busy = True
        self.pending_success = success
        self.progress_kind = progress_kind
        self.overall_progress.reset()
        self.last_progress_log_message = ""
        self.last_progress_log_percentage = -10.0
        self.progress_var.set(0)
        self.progress_text_var.set("0.00%")
        self.progress_stage_var.set(
            "正在准备"
            if progress_kind == "processing"
            else "正在检查"
        )
        self.status_var.set(
            "正在读取并准备输入数据…"
            if progress_kind == "processing"
            else "正在检查输入数据…"
        )
        self.analyze_button.configure(state="disabled")
        self.process_button.configure(state="disabled")

        def target() -> None:
            try:
                result = worker()
                self.events.put(("success", result))
            except Exception as exc:
                self.events.put(("error", exc, traceback.format_exc()))

        threading.Thread(target=target, daemon=True, name="vector-rule-worker").start()

    def _progress_callback(self, current: int, total: int, message: str) -> None:
        self.events.put(("progress", current, total, message))

    @staticmethod
    def _short_progress_stage(message: str) -> str:
        if "单面优化" in message:
            return "单面最小冗余优化"
        if "经济融合" in message:
            return "经济融合择优"
        if "全局空间覆盖" in message or "严格质检" in message:
            return "覆盖与规则复检"
        if "质检报告" in message or "覆盖效果图" in message:
            return "生成报告和效果图"
        deep = re.search(
            r"深度缩面第\s*(\d+)/(\d+)\s*轮",
            message,
        )
        if deep:
            return (
                f"深度缩面 {deep.group(1)}/"
                f"{deep.group(2)} 轮"
            )
        if "基线" in message:
            return "严格等边基线"
        if (
            "融合" in message
            or "分区" in message
            or "重链" in message
        ):
            return "融合与分区"
        if "写入" in message or "复检" in message:
            return "写盘与复检"
        if "处理完成" in message:
            return "处理完成"
        return "正在计算"

    def _poll_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    _, current, total, message = event
                    if self.progress_kind == "processing":
                        percentage = self.overall_progress.update(
                            current,
                            total,
                            message,
                        )
                    else:
                        percentage = (
                            current / total * 100.0
                            if total
                            else 0.0
                        )
                    self.progress_var.set(percentage)
                    self.progress_text_var.set(
                        f"{percentage:.2f}%"
                    )
                    self.progress_stage_var.set(
                        self._short_progress_stage(message)
                    )
                    self.status_var.set(message)
                    should_log = (
                        message != self.last_progress_log_message
                        and (
                            "完成" in message
                            or "开始" in message
                            or "读取" in message
                            or "检查" in message
                            or percentage
                            >= self.last_progress_log_percentage + 3.0
                        )
                    )
                    if should_log:
                        self._append_log(
                            f"[{percentage:6.2f}%] {message}"
                        )
                        self.last_progress_log_message = message
                        self.last_progress_log_percentage = percentage
                elif kind == "success":
                    self._finish_busy()
                    if self.pending_success:
                        self.pending_success(event[1])
                elif kind == "error":
                    self._finish_busy()
                    exc, trace = event[1], event[2]
                    self.status_var.set("处理失败，原文件未被破坏")
                    self._append_log(f"错误: {exc}\n{trace}")
                    messagebox.showerror("处理失败", str(exc), parent=self.root)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._poll_events)

    def _finish_busy(self) -> None:
        self.busy = False
        self.analyze_button.configure(state="normal")
        self.process_button.configure(state="normal")

    def _analysis_done(self, value: object) -> None:
        summary = value
        assert isinstance(summary, DatasetSummary)
        self.feature_var.set(f"{summary.feature_count} 个")
        self.crs_var.set(summary.crs_label.split(" | ")[0])
        self.area_var.set(f"{summary.min_area_km2:.3f} – {summary.max_area_km2:.3f} km²")
        self.noncompliant_var.set(f"{summary.noncompliant_count} 个")
        self._populate_reports(summary.reports, analysis=True)
        self.progress_var.set(100)
        self.progress_text_var.set("100.00%")
        self.progress_stage_var.set("检查完成")
        self.status_var.set(f"检查完成：{summary.noncompliant_count}/{summary.feature_count} 个要素不达当前规则")
        self._append_log(
            f"检查完成 | 要素 {summary.feature_count} | 无效 {summary.invalid_count} | "
            f"不达标 {summary.noncompliant_count} | CRS {summary.crs_label}"
        )

    def _processing_done(self, value: object) -> None:
        result = value
        assert isinstance(result, ProcessResult)
        self.last_output = result.output_path
        self.feature_var.set(f"{result.input_feature_count} → {result.output_feature_count}")
        self.noncompliant_var.set("0 个")
        after_areas = [r.after.area_km2 for r in result.reports]
        self.area_var.set(f"{min(after_areas):.3f} – {max(after_areas):.3f} km²")
        self._populate_reports(result.reports, analysis=False)
        percentage = self.overall_progress.complete()
        self.progress_var.set(percentage)
        self.progress_text_var.set(f"{percentage:.2f}%")
        self.progress_stage_var.set("处理完成")
        self.status_var.set(
            f"处理完成：{result.input_feature_count} 个输入 / {result.input_part_count} 个分片"
            f"，生成 {result.output_feature_count} 个面，融合 {result.merged_group_count} 组"
        )
        self._append_log(f"输出: {result.output_path}")
        if result.backup_path:
            self._append_log(f"备份: {result.backup_path}")
        if result.report_path:
            self._append_log(f"质检 CSV: {result.report_path}")
        if result.json_report_path:
            self._append_log(f"质检 JSON: {result.json_report_path}")
        if result.preview_path:
            self._append_log(f"覆盖效果图: {result.preview_path}")
        self._append_log(
            f"原面积合计: {result.source_area_km2:.6f} km² | "
            f"新面积合计: {result.output_area_km2:.6f} km² | "
            f"新增采购面积: {result.added_area_km2:.6f} km²"
        )
        self._append_log(
            f"全局未覆盖: {result.uncovered_measure:.6f} {result.uncovered_unit} | "
            f"耗时: {result.elapsed_seconds:.2f} 秒"
        )
        message = (
            f"处理成功。\n\n输入要素: {result.input_feature_count}\n输入分片: {result.input_part_count}\n"
            f"输出面: {result.output_feature_count}\n"
            f"融合组: {result.merged_group_count}\n已修改来源要素: {result.changed_count}\n"
            f"原面积合计: {result.source_area_km2:.6f} km²\n"
            f"新面积合计: {result.output_area_km2:.6f} km²\n"
            f"新增采购面积: {result.added_area_km2:.6f} km²\n"
            f"全局未覆盖: {result.uncovered_measure:.6f} {result.uncovered_unit}\n"
            f"耗时: {result.elapsed_seconds:.2f} 秒\n"
            f"输出: {result.output_path}"
        )
        if result.backup_path:
            message += f"\n备份: {result.backup_path}"
        messagebox.showinfo("处理完成", message, parent=self.root)

    def _populate_reports(self, reports: list[FeatureReport], *, analysis: bool) -> None:
        self.tree.delete(*self.tree.get_children())
        for report in reports:
            after_area = "--" if analysis else f"{report.after.area_km2:.3f}"
            after_edge = "--" if analysis else f"{report.after.min_edge_km:.3f}"
            edge_range = (
                "--"
                if analysis
                else f"{report.after.min_edge_km:.2f}–{report.after.max_edge_km:.2f}"
            )
            tag = "warning" if analysis and report.status == "不达标" else ("changed" if report.changed else "")
            self.tree.insert(
                "",
                "end",
                values=(
                    ",".join(
                        report.source_labels
                        or [
                            str(value)
                            for value in (
                                report.source_indices
                                or [report.index]
                            )
                        ]
                    ),
                    report.status,
                    f"{report.before.area_km2:.3f}",
                    after_area,
                    f"{report.before.min_edge_km:.3f}",
                    after_edge,
                    edge_range,
                    (
                        "--"
                        if analysis
                        else report.after.min_part_effective_corner_count
                    ),
                ),
                tags=(tag,) if tag else (),
            )

    def _append_log(self, message: str) -> None:
        self.log.insert("end", message.rstrip() + "\n")
        self.log.see("end")

    def _open_output_folder(self) -> None:
        path = self.last_output
        if path is None:
            try:
                input_path = self._input_path()
                path = self._output_path(input_path)
            except Exception:
                path = None
        folder = path.parent if path else None
        if folder and folder.exists():
            os.startfile(str(folder))
        else:
            messagebox.showinfo("提示", "尚无可打开的输出目录", parent=self.root)

    def _show_help(self) -> None:
        messagebox.showinfo(
            "规则与计算说明",
            "硬性规则\n"
            "输出必须完整覆盖输入；外环任意一条边不小于设定的最短边；多边形最小宽度不小于"
            "设定值；每个输出面面积不小于阈值；最小内角不小于设定角度；至少 4 个有效顶点；"
            "无孔洞、无自相交、无三角形。最短边和宽度填 0 表示该项不限制。\n\n"
            "最小冗余算法\n"
            "算法不直接移动原始节点，而是生成多方向外包络、网格覆盖、边界简化和贴边缩面候选。"
            "每个候选都先检查完整覆盖和全部硬性规则，再按输出面积从小到大择优。"
            "这是受约束候选搜索，不宣称数学上的全局最优；深度搜索会增加候选，通常面积更小但耗时更长。\n\n"
            "融合\n"
            "相交或距离不大于阈值的范围可以组成候选融合组，并以全部来源范围重新优化。"
            "只有融合后的实际采购总面积更小才会接受，不会为了减少面数而增加采购面积。\n\n"
            "点与线\n"
            "点/线 SHP、GeoJSON、KML 可直接加载并输出多边形。5 km + 25 km² 的孤立点通常生成"
            "以点为中心的约 5 km × 5 km 面；相邻点或线同样只做经济融合。\n\n"
            "安全性\n"
            "默认增加 5 m 覆盖保险，防止投影和写盘往返产生数值漏边；它不是 5 km 缓冲。"
            "覆盖 Shapefile 时，.shp/.dbf/.shx/.prj 等整套文件会先备份。只有写盘后逐面质检和"
            "全局空间覆盖复检都通过，进度才会到 100%。\n\n"
            "属性\n"
            "原属性保留。MC_AREA 是新面积，MC_ADDED 是新增面积，MC_EDGE 是最短边，MC_WIDTH 是"
            "最小宽度，MC_ANGLE 是最小内角，MC_VERT 是顶点数，MC_SRCS 是来源编号，MC_METHOD 是算法路径。",
            parent=self.root,
        )

    def _center_window(self) -> None:
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = max(0, (self.root.winfo_screenwidth() - width) // 2)
        y = max(0, (self.root.winfo_screenheight() - height) // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")


def run_gui() -> None:
    root = Tk()
    VectorRuleApp(root)
    root.mainloop()
