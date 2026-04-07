from __future__ import annotations


def app_stylesheet() -> str:
    return """
    QMainWindow, QScrollArea, QWidget#RootWidget, QWidget#ScrollBody {
        background: #edf2f1;
    }
    QWidget {
        color: #1e2f33;
        font-family: "Segoe UI";
        font-size: 10pt;
    }
    QLabel {
        background: transparent;
    }
    QLabel#TitleLabel {
        color: #f6fffd;
        font-size: 24pt;
        font-weight: 700;
        letter-spacing: 0.2px;
    }
    QLabel#SubtitleLabel {
        color: rgba(234, 250, 246, 0.88);
        font-size: 10pt;
        line-height: 1.35;
    }
    QLabel#SectionLabel {
        color: #17363b;
        font-size: 13pt;
        font-weight: 700;
    }
    QLabel#CardHint {
        color: #5c7176;
        font-size: 9pt;
    }
    QLabel#TimingLabel {
        color: #385155;
        font-size: 9.2pt;
        line-height: 1.35;
    }
    QLabel#StatusLabel {
        color: #0d6f5c;
        font-weight: 700;
        font-size: 10pt;
    }
    QLabel#SummaryLabel {
        color: #30464b;
        font-size: 9.5pt;
    }
    QFrame#Sidebar {
        background: qlineargradient(
            x1: 0, y1: 0, x2: 1, y2: 1,
            stop: 0 #0f3f46,
            stop: 0.45 #175a62,
            stop: 1 #0d2730
        );
        border-radius: 28px;
    }
    QFrame#SidebarHero {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 22px;
    }
    QFrame#Card {
        background: #fbfcfb;
        border: 1px solid #d8e3e1;
        border-radius: 20px;
    }
    QFrame#HighlightCard {
        background: #f3fbf8;
        border: 1px solid #cce7e0;
        border-radius: 20px;
    }
    QFrame#CollapsibleSection {
        background: #ffffff;
        border: 1px solid #dbe5e3;
        border-radius: 18px;
    }
    QFrame#SectionHeader {
        background: transparent;
        border: none;
    }
    QFrame#SectionContent {
        background: #f8fbfa;
        border-top: 1px solid #e3ecea;
        border-bottom-left-radius: 18px;
        border-bottom-right-radius: 18px;
    }
    QLabel#SectionSubtle {
        color: #667a7f;
        font-size: 8.8pt;
    }
    QToolButton#SectionToggle {
        background: transparent;
        border: none;
        color: #17363b;
        font-size: 11pt;
        font-weight: 700;
        padding: 0;
        text-align: left;
    }
    QToolButton#SectionToggle:hover {
        color: #0c7a65;
    }
    QCheckBox#SectionEnable {
        color: #2a4a4f;
        font-weight: 600;
    }
    QPushButton {
        background: #1f8e79;
        color: white;
        border: none;
        border-radius: 13px;
        padding: 11px 16px;
        font-weight: 700;
    }
    QPushButton:hover {
        background: #177462;
    }
    QPushButton:pressed {
        background: #125b4e;
    }
    QPushButton:disabled {
        background: #aac5be;
        color: #eef5f3;
    }
    QPushButton#GhostButton {
        background: #eef5f4;
        color: #17363b;
        border: 1px solid #cfdbd9;
        min-width: 92px;
    }
    QPushButton#GhostButton:hover {
        background: #e4eeec;
    }
    QPushButton#StopButton {
        background: #9f2f2f;
        color: #fff7f6;
        border: 1px solid #8c2323;
    }
    QPushButton#StopButton:hover {
        background: #872424;
    }
    QPushButton#StopButton:pressed {
        background: #6c1c1c;
    }
    QPushButton#StopButton:disabled {
        background: #bcc6c4;
        color: #eef3f2;
        border: 1px solid #bcc6c4;
    }
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
        background: #ffffff;
        border: 1px solid #cfdbd9;
        border-radius: 11px;
        padding: 8px 10px;
        selection-background-color: #1f8e79;
    }
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {
        border: 1px solid #1f8e79;
    }
    QComboBox::drop-down, QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
        border: none;
        width: 22px;
    }
    QCheckBox {
        spacing: 8px;
    }
    QCheckBox::indicator {
        width: 18px;
        height: 18px;
        border-radius: 6px;
        border: 1px solid #9fb8b5;
        background: white;
    }
    QCheckBox::indicator:checked {
        background: #1f8e79;
        border: 1px solid #1f8e79;
    }
    QProgressBar {
        background: #e4ebea;
        border: none;
        border-radius: 10px;
        text-align: center;
        color: #17363b;
        min-height: 20px;
        font-weight: 600;
    }
    QProgressBar::chunk {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1f8e79, stop:1 #62c1ad);
        border-radius: 10px;
    }
    QTextEdit {
        background: #0f2328;
        color: #dbf0ea;
        border: 1px solid #16343c;
        font-family: "Consolas";
        line-height: 1.25;
    }
    QMessageBox {
        background: #f4f8f7;
    }
    QScrollBar:vertical {
        width: 10px;
        background: transparent;
        margin: 4px 0 4px 0;
    }
    QScrollBar::handle:vertical {
        background: #b8c9c6;
        border-radius: 5px;
        min-height: 24px;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0;
    }
    """
