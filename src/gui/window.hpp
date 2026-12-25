#pragma once
#include "table.hpp"
#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QPushButton>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>
namespace desk {
class Window final : public QMainWindow {
    std::unique_ptr<Observer> viewer;
    QTimer timer;
    enum Pace { Still, Normal, Hand, Finish } pace = Still;
    QString loadedPath;
    uint64_t loadedSeed = 42;
    QComboBox *files = new QComboBox, *speeds = new QComboBox, *seats = new QComboBox,
              *mode = new QComboBox, *age = new QComboBox;
    QLineEdit *seed = new QLineEdit("42");
    QLabel *metadata = new QLabel, *status = new QLabel, *desc = new QLabel, *detail = new QLabel,
           *criticText = new QLabel;
    QPushButton *playButton = new QPushButton("Play"), *resultButton = new QPushButton("Result");
    Table *table = new Table;
    QTextBrowser *recent = new QTextBrowser, *overlay = new QTextBrowser(table);
    QCheckBox *critic = new QCheckBox, *showInspector = new QCheckBox("Inspector");
    QTableWidget *actions = new QTableWidget;
    QWidget *side = new QWidget;
    int selectedAge = 0;
    int speed() const;
    void tick();
    void refresh();
    void inspect();
    void features();
    void choose(const QString &);
    void reload();
    void start(bool replay = false);
    void run(Pace);
    void step();
    void configure();
    void fail(const QString &);
    bool automaticTest = false;
    void saveShot(const QString &);

  public:
    Window(const QString &file, const QString &number, bool sample, bool smoke);
    void smokeTest(const QString &out);
    bool eventFilter(QObject *, QEvent *) override;
};
} // namespace desk
