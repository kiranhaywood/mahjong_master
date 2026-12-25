#pragma once
#include "mahjong/ai/observer.hpp"
#include <QPainter>
#include <QTextBrowser>
#include <QWidget>
namespace desk {
using namespace mj;
QString tileName(int x);
QString player(int p);
QString roundName(int r);
QString actionName(const Candidate &c);
QString stage(Phase ph);
QString events(const Frame &f);
QString summary(const Frame &f, const PPO &ppo);
class Table final : public QWidget {
  public:
    explicit Table(QWidget *parent = nullptr);
    void showFrame(Frame f);
    static void tileFace(QPainter &, int x, QRectF box, bool drawn = false, bool claimed = false,
                         bool declaration = false);

  protected:
    void paintEvent(QPaintEvent *) override;

  private:
    std::optional<Frame> frame;
    void seat(QPainter &, int j, const History &);
    void center(QPainter &);
};
} // namespace desk
