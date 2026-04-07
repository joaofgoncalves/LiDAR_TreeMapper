from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class CardFrame(QFrame):
    def __init__(self, title: str | None = None, highlight: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("HighlightCard" if highlight else "Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)
        if title:
            label = QLabel(title)
            label.setObjectName("SectionLabel")
            layout.addWidget(label)
        self.body_layout = layout


class StatLine(QWidget):
    def __init__(self, label: str, value: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        key = QLabel(label)
        val = QLabel(value)
        val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(key)
        layout.addStretch(1)
        layout.addWidget(val)


class CollapsibleSection(QFrame):
    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CollapsibleSection")

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("SectionHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(14, 12, 14, 12)
        header_layout.setSpacing(12)

        self.toggle_button = QToolButton()
        self.toggle_button.setObjectName("SectionToggle")
        self.toggle_button.setText(title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(expanded)
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

        title_wrap = QWidget()
        title_layout = QVBoxLayout(title_wrap)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(2)
        title_layout.addWidget(self.toggle_button)
        if subtitle:
            subtitle_label = QLabel(subtitle)
            subtitle_label.setObjectName("SectionSubtle")
            subtitle_label.setWordWrap(True)
            title_layout.addWidget(subtitle_label)

        self.enabled_check = QCheckBox("Run")
        self.enabled_check.setChecked(True)
        self.enabled_check.setObjectName("SectionEnable")

        header_layout.addWidget(title_wrap, stretch=1)
        header_layout.addWidget(self.enabled_check, stretch=0, alignment=Qt.AlignmentFlag.AlignTop)
        root_layout.addWidget(header)

        self.content_frame = QFrame()
        self.content_frame.setObjectName("SectionContent")
        self.content_layout = QVBoxLayout(self.content_frame)
        self.content_layout.setContentsMargins(14, 6, 14, 14)
        self.content_layout.setSpacing(10)
        self.content_frame.setVisible(expanded)
        root_layout.addWidget(self.content_frame)

        self.toggle_button.toggled.connect(self.set_expanded)

    def setContentLayout(self, layout: QVBoxLayout) -> None:
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            child = item.widget()
            if child is not None:
                child.setParent(None)
        self.content_layout.addLayout(layout)

    def set_expanded(self, expanded: bool) -> None:
        if self.toggle_button.isChecked() != expanded:
            self.toggle_button.blockSignals(True)
            self.toggle_button.setChecked(expanded)
            self.toggle_button.blockSignals(False)
        self.toggle_button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.content_frame.setVisible(expanded)
        self.toggled.emit(expanded)

    def is_expanded(self) -> bool:
        return self.toggle_button.isChecked()
