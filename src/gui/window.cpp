#include "window.hpp"
#include <QApplication>
#include <QDateTime>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QHeaderView>
#include <QMessageBox>
#include <QRandomGenerator>
#include <QScrollArea>
#include <QShortcut>
#include <QSplitter>
#include <QToolBar>
#include <iostream>
namespace desk {
namespace {
QLabel *heading(const QString &text) {
    auto h = new QLabel(text);
    h->setObjectName("heading");
    return h;
}
QString compact(QString path) {
    return QFileInfo(path).dir().dirName() + " / " + QFileInfo(path).fileName();
}
} // namespace
Window::Window(const QString &file, const QString &number, bool sample, bool smoke) {
    automaticTest = smoke;
    setWindowTitle("Mahjong Master  •  Match viewer");
    resize(1230, 830);
    configure();
    seed->setText(number);
    mode->setCurrentIndex(sample);
    reload();
    if (!file.isEmpty())
        choose(file);
    if (files->count())
        start();
}
void Window::configure() {
    auto root = new QWidget;
    setCentralWidget(root);
    auto layout = new QVBoxLayout(root);
    layout->setSpacing(8);
    layout->setContentsMargins(12, 10, 12, 10);
    setStyleSheet(R"(
        QWidget {font-family:"Helvetica Neue";font-size:13px;color:#192f37;}
        QMainWindow, QWidget#root {background:#edf2f3;}
        QLabel {background:transparent;}
        QLabel#heading {color:#1c695b; font-size:12px; font-weight:700;letter-spacing:1px;}
        QLineEdit, QComboBox, QPushButton { background:#ffffff;border:1px solid #c8d6d7;border-radius:6px;padding:5px 8px;min-height:17px;}
        QPushButton { font-weight:500; }
        QPushButton:hover {background:#e1eee9;border-color:#51a18d;}
        QPushButton:pressed {background:#c3e4da;}
        QPushButton:disabled {color:#859596;}
        QPushButton#go {background:#116654;color:white;border-color:#116654;font-weight:bold;}
        QPushButton#go:hover {background:#24886e;}
        QCheckBox {padding:3px;}
        QComboBox QAbstractItemView {color:#18332e;background:white;selection-background-color:#15705d;selection-color:white;}
        QTableWidget, QTextBrowser {background:#ffffff; alternate-background-color:#f5f8fa; border:1px solid #d5dfe0; border-radius:6px;selection-background-color:#297a70;selection-color:white;}
        QHeaderView::section {color:#475d65;background:#e5ecee;border:none;padding:4px 1px;font-weight:600;}
        QTextBrowser#overlay {border:2px solid #8ecfbc; border-radius:10px; padding:14px; font-size:14px; background:#f7fbfa; }
        QSplitter::handle {background:transparent;}
        )");
    root->setObjectName("root");
    auto first = new QHBoxLayout;
    first->addWidget(heading("MAHJONG MASTER"));
    files->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    files->setMinimumWidth(125);
    files->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    first->addWidget(files, 1);
    auto button = [&](QHBoxLayout *box, QString name, auto fn) {
        auto b = new QPushButton(name);
        box->addWidget(b);
        connect(b, &QPushButton::clicked, this, fn);
        return b;
    };
    button(first, "Browse…", [this] {
        run(Still);
        auto f = QFileDialog::getOpenFileName(this, "Open a trusted checkpoint", "runs", "Policy (*.pt)");
        if (!f.isEmpty()) {
            choose(f);
            start();
        }
    });
    button(first, "Refresh", [this] { reload(); });
    first->addWidget(new QLabel("Seed"));
    seed->setMinimumWidth(80);
    seed->setMaximumWidth(171);
    seed->setMaxLength(20);
    first->addWidget(seed);
    mode->addItems({"Greedy", "Sample"});
    first->addWidget(mode);
    button(first, "Start match", [this] { start(); })->setObjectName("go");
    button(first, "New seed", [this] {
        seed->setText(QString::number(QRandomGenerator::system()->generate64()));
        start();
    });
    button(first, "Restart", [this] { start(true); });
    layout->addLayout(first);
    metadata->setWordWrap(true);
    metadata->setTextFormat(Qt::PlainText);
    metadata->setText("Select a trusted local checkpoint to begin.");
    layout->addWidget(metadata);
    auto split = new QSplitter;
    layout->addWidget(split, 1);
    split->addWidget(table);
    overlay->setObjectName("overlay");
    overlay->hide();
    table->installEventFilter(this);
    auto right = new QVBoxLayout(side);
    right->setContentsMargins(8, 1, 2, 2);
    right->setSpacing(6);
    side->setMinimumWidth(370);
    auto top = new QHBoxLayout;
    top->addWidget(heading("DECISION"));
    top->addStretch();
    age->addItems({"Current / latest choice", "Last action", "Last choice"});
    top->addWidget(age);
    right->addLayout(top);
    desc->setWordWrap(true);
    desc->setMinimumHeight(65);
    right->addWidget(desc);
    actions->setColumnCount(5);
    actions->setHorizontalHeaderLabels({"Action", "Logit", "Chance", "Sh.", "Outs"});
    actions->verticalHeader()->hide();
    actions->setShowGrid(false);
    actions->verticalHeader()->setMinimumSectionSize(19);
    actions->verticalHeader()->setDefaultSectionSize(23);
    actions->setEditTriggers(QTableWidget::NoEditTriggers);
    actions->setSelectionBehavior(QTableWidget::SelectRows);
    actions->setSelectionMode(QTableWidget::SingleSelection);
    actions->setAlternatingRowColors(true);
    actions->horizontalHeader()->setMinimumSectionSize(32);
    actions->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    actions->setColumnWidth(1, 71);
    actions->setColumnWidth(2, 68);
    actions->setColumnWidth(3, 40);
    actions->setColumnWidth(4, 44);
    actions->setMinimumHeight(88);
    right->addWidget(actions, 4);
    auto key = new QLabel("✓ Selected    ★ Highest    ↗ Drawn    * Red five");
    key->setStyleSheet("color:#385966;font-size:12px;");
    right->addWidget(key);
    detail->setWordWrap(true);
    detail->setMinimumHeight(67);
    right->addWidget(detail);
    critic->setText("Show critic");
    right->addWidget(critic);
    criticText->setWordWrap(true);
    right->addWidget(criticText);
    criticText->hide();
    right->addWidget(heading("RECENT EVENTS"));
    recent->setMinimumHeight(54);
    recent->setMaximumHeight(145);
    right->addWidget(recent, 1);
    split->addWidget(side);
    split->setChildrenCollapsible(false);
    split->setSizes({782, 426});
    auto bar = new QHBoxLayout;
    playButton->setObjectName("go");
    playButton->setMinimumWidth(59);
    bar->addWidget(playButton);
    connect(playButton, &QPushButton::clicked, this, [this] { run(pace == Still ? Normal : Still); });
    button(bar, "Step", [this] {
        step();
    })->setToolTip("One engine decision or simultaneous response group");
    button(bar, "Next hand", [this] { run(Hand); });
    button(bar, "Finish", [this] { run(Finish); });
    bar->addWidget(resultButton);
    connect(resultButton, &QPushButton::clicked, this,
            [this] { overlay->setVisible(overlay->isHidden()); });
    resultButton->setEnabled(false);
    speeds->addItems({"0.25×", "0.5×", "1×", "2×", "5×", "Max"});
    speeds->setCurrentIndex(2);
    bar->addWidget(speeds);
    bar->addStretch();
    bar->addWidget(new QLabel("Perspective"));
    for (int i = 0; i < 4; i++)
        seats->addItem(player(i));
    bar->addWidget(seats);
    showInspector->setChecked(true);
    bar->addWidget(showInspector);
    layout->addLayout(bar);
    status->setWordWrap(true);
    layout->addWidget(status);
    connect(seats, &QComboBox::currentIndexChanged, this, [this] { refresh(); });
    connect(age, &QComboBox::currentIndexChanged, this, [this] { inspect(); });
    connect(critic, &QCheckBox::toggled, this, [this](bool on) {
        criticText->setVisible(on);
        inspect();
    });
    connect(showInspector, &QCheckBox::toggled, this, [this](bool on) {
        side->setVisible(on);
        refresh();
    });
    connect(actions, &QTableWidget::currentCellChanged, this, [this] { features(); });
    connect(speeds, &QComboBox::currentIndexChanged, this, [this] {
        if (pace == Normal)
            timer.start(speed());
    });
    connect(seed, &QLineEdit::returnPressed, this, [this] { start(); });
    connect(&timer, &QTimer::timeout, this, [this] { tick(); });
    connect(new QShortcut(QKeySequence(Qt::Key_Space), this), &QShortcut::activated, playButton,
            &QPushButton::click);
    connect(new QShortcut(QKeySequence(Qt::Key_Right), this), &QShortcut::activated, this,
            [this] { step(); });
}
bool Window::eventFilter(QObject *obj, QEvent *event) {
    if (obj == table && event->type() == QEvent::Resize) {
        int dx = std::max(12, table->width() / 12), dy = std::max(10, table->height() / 8);
        overlay->setGeometry(table->rect().adjusted(dx, dy, -dx, -dy));
    }
    return QMainWindow::eventFilter(obj, event);
}
void Window::choose(const QString &path) {
    QString absolute = QFileInfo(path).absoluteFilePath();
    int i = files->findData(absolute);
    if (i < 0) {
        files->insertItem(0, compact(path), absolute);
        files->setItemData(0, absolute, Qt::ToolTipRole);
        i = 0;
    }
    files->setCurrentIndex(i);
}
void Window::reload() {
    auto old = files->currentData().toString();
    files->clear();
    QDirIterator it("runs", {"*.pt"}, QDir::Files, QDirIterator::Subdirectories);
    QList<QFileInfo> list;
    while (it.hasNext())
        list << it.nextFileInfo();
    std::sort(list.begin(), list.end(),
              [](auto &a, auto &b) { return a.lastModified() < b.lastModified(); });
    for (auto &item : list)
        choose(item.absoluteFilePath());
    if (!old.isEmpty())
        choose(old);
    else if (QFile::exists("runs/p2-study/latest.pt"))
        choose("runs/p2-study/latest.pt");
}
void Window::fail(const QString &message) {
    run(Still);
    if (automaticTest)
        throw std::runtime_error(message.toStdString());
    QMessageBox::critical(this, "Match viewer", message);
}
void Window::start(bool replay) {
    run(Still);
    bool ok = false;
    auto number = seed->text().toULongLong(&ok);
    QString file = files->currentData().toString();
    bool greedy = mode->currentIndex() == 0;
    if (replay && viewer) {
        file = loadedPath;
        number = loadedSeed;
        ok = true;
        greedy = viewer->isGreedy();
        seed->setText(QString::number(number));
        choose(file);
        mode->setCurrentIndex(!greedy);
        viewer->restart(loadedSeed);
        age->setCurrentIndex(0);
        refresh();
        return;
    }
    if (!ok || seed->text().startsWith("-")) {
        fail("Use a seed between 0 and 18446744073709551615.");
        return;
    }
    if (!QFileInfo(file).isFile()) {
        fail("Choose a local .pt checkpoint before starting a match.");
        return;
    }
    try {
        auto next = std::make_unique<Observer>(file.toStdString(), number, greedy);
        viewer = std::move(next);
        loadedPath = file;
        loadedSeed = number;
        auto &c = viewer->settings();
        critic->setChecked(false);
        age->setCurrentIndex(0);
        critic->setText(c.arch.privileged ? "Debug critic · includes hidden information"
                                          : "Show observable critic");
        auto date = QFileInfo(file).lastModified().toString("yyyy-MM-dd hh:mm");
        metadata->setText(QString("%1  ·  CPU  ·  %2 channels / %3 blocks  ·  Cycle %4  ·  %5 matches  ·  "
                                  "%6 decisions  ·  File modified %7")
                              .arg(compact(file))
                              .arg(c.arch.d)
                              .arg(c.arch.blocks)
                              .arg(c.cycle)
                              .arg(!c.matches && c.cycle ? "unknown" : QString::number(c.matches))
                              .arg(c.samples)
                              .arg(date));
        refresh();
    } catch (const std::exception &e) {
        fail("Cannot open " + file + "\n" + QString::fromUtf8(e.what()));
    }
}
int Window::speed() const {
    static constexpr int milliseconds[] = {2000, 1000, 500, 250, 100, 0};
    return milliseconds[speeds->currentIndex()];
}
void Window::run(Pace target) {
    if (!viewer || viewer->done())
        target = Still;
    pace = target;
    timer.stop();
    playButton->setText(pace == Still ? "Play" : "Pause");
    if (target != Still)
        timer.start(target == Normal ? speed() : 0);
}
void Window::step() {
    run(Still);
    if (!viewer || viewer->done())
        return;
    try {
        viewer->advance();
        refresh();
    } catch (const std::exception &e) {
        fail(e.what());
    }
}
void Window::tick() {
    if (pace == Still || !viewer)
        return;
    try {
        bool fast = pace != Normal || !speed();
        QElapsedTimer chunk;
        chunk.start();
        do {
            viewer->advance();
            if (viewer->done() || (pace == Hand && viewer->handOver())) {
                run(Still);
                break;
            }
            if (viewer->handOver() && pace == Normal) {
                timer.start(std::max(900, 2 * speed()));
                break;
            }
            if (pace == Normal && timer.interval() != speed())
                timer.start(speed());
        } while (fast && chunk.elapsed() < 10);
        refresh();
    } catch (const std::exception &e) {
        fail(e.what());
    }
}
void Window::refresh() {
    if (!viewer)
        return;
    auto f = viewer->frame(seats->currentIndex());
    auto &s = f.visible;
    table->showFrame(f);
    QString phase = stage(s.phase());
    if (!viewer->handOver())
        phase = s.response() ? phase + " to " + player(s.actor()) : player(s.actor()) + " · " + phase;
    status->setText(QString("%1  ·  Seed %2  ·  Step %3  ·  %4        Ivory = tedashi     Blue = tsumogiri "
                            "    Slash = called     Gold = riichi")
                        .arg(viewer->isGreedy() ? "Greedy" : "Sampling")
                        .arg(loadedSeed)
                        .arg(f.step)
                        .arg(phase));
    resultButton->setEnabled(viewer->handOver());
    if (viewer->handOver()) {
        overlay->setHtml(summary(f, viewer->settings().ppo));
        overlay->show();
        overlay->raise();
    } else
        overlay->hide();
    if (showInspector->isChecked()) {
        recent->setPlainText(events(f));
        inspect();
    }
}
} // namespace desk
