#include "table.hpp"
#include <QPainterPath>
#include <cmath>
namespace desk {
namespace {
const QColor ink("#122d37"), foam("#d0e9e0"), mint("#69f2c4"), gold("#ffcf76"), ruby("#c42932");
QFont font(int size, bool bold = false) {
    QFont f("Helvetica Neue");
    f.setPixelSize(size);
    f.setWeight(bold ? QFont::Bold : QFont::Medium);
    return f;
}
void label(QPainter &p, QRectF box, const QString &text, int size, QColor color, bool bold = false) {
    p.setPen(color);
    p.setFont(font(size, bold));
    p.drawText(box, Qt::AlignCenter, text);
}
void pill(QPainter &p, QRectF box, QColor c, double r = 6) {
    p.setPen(Qt::NoPen);
    p.setBrush(c);
    p.drawRoundedRect(box, r, r);
}
const QStringList winds = {"East", "South", "West", "North"};
const QStringList honors = {"東", "南", "西", "北", "白", "發", "中"};
void design(QPainter &p, int x) {
    // Coordinates on an ivory 36 by 50 tile. Corner rank remains readable
    // at discard size, independently of pip count and colour.
    int n = rank(normal(x)), s = suit(x);
    QColor base = red(x) ? ruby : s == 1 ? QColor("#204e9b") : s == 2 ? QColor("#0c775b") : ink;
    if (s == 3) {
        auto c = n == 6 ? QColor("#087251") : n == 7 ? ruby : ink;
        if (n == 5) {
            p.setPen(QPen(QColor("#385d9a"), 2));
            p.setBrush(Qt::NoBrush);
            p.drawRoundedRect(QRectF(5, 6, 26, 36), 3, 3);
        }
        label(p, {1, 1, 34, 43}, honors[n - 1], n == 5 ? 19 : 28, c, true);
        return;
    }
    if (s == 0) {
        label(p, {0, 0, 36, 24}, QString::number(n), 23, base, true);
        label(p, {1, 22, 34, 24}, "萬", 21, ruby, true);
    } else {
        label(p, {0, -1, 14, 16}, QString::number(n), 14, base, true);
        if (red(x))
            pill(p, {24, 4, 7, 7}, ruby, 3.5);
        auto pip = [&](double xx, double yy, double r) {
            p.setPen(Qt::NoPen);
            p.setBrush(base);
            if (s == 1) {
                p.drawEllipse(QPointF(xx, yy), r, r);
                p.setBrush(QColor("#ffffee"));
                p.drawEllipse(QPointF(xx, yy), r * .54, r * .54);
                p.setBrush(red(x) ? ruby : base);
                p.drawEllipse(QPointF(xx, yy), r * .24, r * .24);
            } else {
                p.drawRoundedRect(QRectF(xx - r * .62, yy - r * 1.25, 1.24 * r, 2.5 * r), 1.5, 1.5);
                p.setPen(QPen(QColor("#f2efc5"), .75));
                p.drawLine(QPointF(xx - r * .7, yy), QPointF(xx + r * .7, yy));
            }
        };
        if (n == 1)
            pip(18, 28, 11);
        else if (n <= 5) {
            pip(9, 19, 4.5);
            pip(27, 38, 4.5);
            if (n % 2)
                pip(18, 28.5, 4.5);
            if (n >= 4) {
                pip(27, 19, 4.5);
                pip(9, 38, 4.5);
            }
        } else {
            for (int j = 0; j < 3; j++) {
                int count = n == 6 ? 2 : n == 7 ? (j == 0 ? 1 : 3) : n == 8 ? (j == 1 ? 2 : 3) : 3;
                for (int i = 0; i < count; i++)
                    pip(18 + (i - (count - 1) * .5) * 10, 18 + 10.5 * j, 3.75);
            }
        }
    }
    if (red(x))
        pill(p, {2, 45, 32, 3}, ruby, 1.5);
}
std::vector<int> sortedHand(const GameState &v, int p) {
    std::vector<int> hand(v.hands[p] + v.melds(p) * 3, v.hands[p] + 13);
    std::sort(hand.begin(), hand.end(), [](int x, int y) { return normal(x) < normal(y); });
    return hand;
}
} // namespace
QString player(int p) {
    return "P" + QString::number(p + 1);
}
QString roundName(int r) {
    return winds[r / 4] + " " + QString::number(r % 4 + 1);
}
QString tileName(int x) {
    if (x == empty || !valid(x))
        return "–";
    if (suit(x) == 3)
        return honors[rank(x) - 1];
    return QString::number(rank(normal(x))) + QString("mps")[suit(x)] + (red(x) ? "*" : "");
}
QString stage(Phase ph) {
    static const QStringList labels = {"Deal",
                                       "Draw",
                                       "Draw decision",
                                       "Rinshan",
                                       "After call",
                                       "Discard responses",
                                       "Added kan responses",
                                       "Hand complete",
                                       "Final standings"};
    return labels[ph];
}
QString actionName(const Candidate &c) {
    int a = c.id;
    auto m = c.move;
    if (a == Pass)
        return "Pass";
    if (a == Nine)
        return "Nine terminals";
    if (a == Tsumo)
        return "Tsumo " + tileName(m.x);
    if (a == Ron)
        return "Ron " + tileName(m.x);
    if (a == OpenKan)
        return "Open kan " + tileName(m.x);
    if (a >= Chii)
        return QString(a >= Pung ? "Pon " : "Chi ") + tileName(m.a) + " " + tileName(m.b);
    if (a >= AddedKan)
        return "Add kan " + tileName(m.x);
    if (a >= ConcealedKan)
        return "Closed kan " + tileName(m.x);
    return QString(a >= Ready ? "Riichi " : "Cut ") + tileName(m.x) +
           ((a == DiscardDraw || a == ReadyDraw) ? " ↗" : "");
}
QString events(const Frame &f) {
    static const QStringList kind = {"cut",        "chi",       "pon",    "open kan",
                                     "closed kan", "added kan", "riichi", "dora"};
    History h(f.visible);
    QStringList lines;
    for (int i = h.size - 1; i >= 0 && lines.size() < 14; --i) {
        auto &e = h.events[i];
        QString action = kind[e.kind];
        if (e.kind == Discard)
            action = e.drawn ? "tsumogiri" : "tedashi";
        lines << QString("%1   %2   %3  %4%5")
                     .arg(i + 1, 2)
                     .arg(e.kind == Dora ? "  " : player(e.player), action,
                          e.primary == empty ? "" : tileName(e.primary), e.claimed ? "   called" : "");
    }
    return lines.isEmpty() ? "The hand has just started." : lines.join("\n");
}
Table::Table(QWidget *parent) : QWidget(parent) {
    setMinimumSize(480, 480);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}
void Table::showFrame(Frame f) {
    frame = f;
    update();
}
void Table::tileFace(QPainter &p, int x, QRectF box, bool drawn, bool claimed, bool declaration) {
    p.save();
    p.translate(box.topLeft());
    p.scale(box.width() / 36, box.height() / 50);
    pill(p, {0, 2, 35, 49}, QColor("#062625"), 4);
    pill(p, {0, 0, 35, 49}, x == empty ? QColor("#436580") : QColor("#c6bda8"), 4);
    if (x == empty) {
        pill(p, {0, 0, 35, 46}, QColor("#a1c1ce"), 4);
        pill(p, {2, 2, 31, 42}, QColor("#385b7a"), 3);
        p.setPen(QPen(QColor("#6791a6"), 1.2));
        p.setBrush(Qt::NoBrush);
        p.drawRoundedRect(QRectF(5, 5, 25, 36), 3, 3);
        p.drawEllipse(QPointF(17, 23), 5, 5);
    } else {
        pill(p, {0, 0, 35, 46},
             declaration ? QColor("#ffdd95")
             : drawn     ? QColor("#c7e8ec")
                         : QColor("#fffdf0"),
             4);
        design(p, x);
        if (drawn)
            pill(p, {3, 45, 29, 3}, QColor("#1e9fb1"), 1);
        if (claimed) {
            pill(p, {0, 0, 35, 46}, QColor(20, 50, 48, 92), 4);
            p.setPen(QPen(QColor("#ee8d4a"), 3));
            p.drawLine(QPointF(3, 39), QPointF(32, 7));
        }
    }
    p.restore();
}
void Table::seat(QPainter &p, int j, const History &log) {
    auto &f = *frame;
    auto &v = f.visible;
    int who = (f.self + j) & 3;
    bool over = f.result.type != Ongoing;
    bool active = !over && (v.response() ? v.actor() != who : v.actor() == who);
    p.save();
    p.rotate(-90 * j);
    int wind = rel(who, f.round % 4);
    auto ring = active ? mint : foam;
    QString name = player(who) + "   " + winds[wind] + (!wind ? "  • Dealer" : "");
    if (v.riichi(who))
        name += v.riichi(who) == 1 ? "   Riichi?" : "   Riichi";
    pill(p, {-149, 257, 298, 33}, active ? QColor("#0c483f") : QColor("#103c3c"), 9);
    if (active)
        pill(p, {-145, 266, 4, 15}, mint, 2);
    label(p, {-135, 257, 181, 33}, name, 15, v.riichi(who) ? gold : ring, true);
    p.setPen(QColor("#45746b"));
    p.drawLine(54, 266, 54, 282);
    label(p, {58, 257, 86, 33}, QString::number(100 * v.scores[who]), 18, ring, true);
    bool show = !j || (f.result.type == Win && (f.result.winners & (1 << who)));
    int melds = v.melds(who);
    auto hand = sortedHand(v, who);
    bool extra = v.actor() == who && (v.fresh() || v.phase() == AfterCall || v.phase() == KakanResponse ||
                                      (over && f.result.type == Win && f.result.loser < 0));
    double width = std::min(40., 552. / (14 + melds * 1.5));
    double h = width * 1.4;
    double x = -((hand.size() + extra) * width + (extra ? 12 : 0)) / 2. - melds * 2.0 * width;
    double y = 346 - h * .5;
    for (int t : hand) {
        tileFace(p, show ? t : empty, {x, y, width, h});
        x += width;
    }
    if (extra) {
        x += 12;
        tileFace(p, show ? v.extra_tile : empty, {x, y, width, h});
        if (!j && v.phase() != AfterCall)
            label(p, {x - 9, y - 18, width + 18, 16}, "DRAW", 11, mint, true);
        x += width;
    }
    for (int k = 0; k < melds; k++) {
        auto m = v.hands[who] + 3 * k;
        int type = m[0] >> 6, source = rel(m[1] >> 6, who);
        bool closed = type == 3, added = type == 2 && (m[2] & 64);
        int N = type == 1 || added ? 3 : 4;
        int rotated = closed ? -1 : source == 3 ? 0 : source == 2 ? 1 : N - 1;
        int rest[3] = {id(m[1]), id(m[2]), normal(m[0])};
        int fourth = normal(m[0]);
        if (added) {
            // The compact triplet preserves all physical copies. Only the
            // public history distinguishes a red pon from a red upgrade.
            for (auto &e : log)
                if (e.kind == Kakan && e.player == who && normal(e.primary) == normal(m[0]))
                    fourth = e.primary;
            if (red(fourth))
                rest[1] = normal(m[0]);
        }
        int idx = 0;
        x += 11;
        double w = width * .84, ht = w * 1.4;
        for (int i = 0; i < N; i++) {
            if (i == rotated) {
                auto side = [&](double dy) {
                    p.save();
                    p.translate(x, y + h - dy);
                    p.rotate(-90);
                    tileFace(p, dy ? fourth : id(m[0]), {0, 0, w, ht});
                    p.restore();
                };
                side(0);
                if (added)
                    side(w);
                x += ht;
            } else {
                int face = closed ? (i == 0 || i == 3 ? empty
                                     : i == 1         ? id(m[1])
                                                      : normal(m[0]))
                                  : rest[idx++];
                tileFace(p, face, {x, y + h - ht, w, ht});
                x += w;
            }
        }
    }
    int number = 0;
    for (auto &e : log)
        if (e.kind == Discard && e.player == who)
            number++;
    const int cols = std::max(6, (number + 3) / 4);
    double w = std::min(number <= 18 ? 31. : 25., 184. / cols), ht = 1.4 * w;
    int i = 0;
    x = -3 * w;
    bool ready = false;
    for (auto &e : log)
        if (e.player == who) {
            if (e.kind == Riichi)
                ready = true;
            if (e.kind != Discard)
                continue;
            if (i % cols == 0)
                x = -cols * w / 2;
            double row = 103 + i / cols * (ht + 1.5);
            if (ready) {
                p.save();
                p.translate(x, row + ht);
                p.rotate(-90);
                tileFace(p, e.primary, {0, 0, w, ht}, e.drawn, e.claimed, true);
                p.restore();
                x += ht;
                ready = false;
            } else {
                tileFace(p, e.primary, {x, row, w, ht}, e.drawn, e.claimed);
                x += w;
            }
            i++;
        }
    p.restore();
}
void Table::center(QPainter &p) {
    auto &f = *frame;
    auto &v = f.visible;
    pill(p, {-97, -97, 194, 194}, QColor("#487a6b"), 13);
    pill(p, {-95, -95, 190, 190}, QColor("#102e32"), 12);
    label(p, {-91, -89, 182, 27}, roundName(f.round), 23, foam, true);
    label(p, {-91, -60, 182, 20}, QString("%1 live    •    %2 honba").arg(v.left()).arg(f.honba), 15, mint);
    label(p, {-91, -38, 182, 20}, QString("Deposits   %1").arg(v.sticks() * 1000), 14, gold);
    p.setPen(QColor("#356258"));
    p.drawLine(-77, -12, 77, -12);
    label(p, {-91, -7, 182, 19}, "DORA INDICATORS", 11, foam, true);
    for (int k = 0; k < 5; k++)
        tileFace(p, k < v.dora() ? v.wall[74 + k] : empty, {-76. + 31 * k, 15, 29, 41});
    QString status = f.result.type == Ongoing
                         ? (v.response() ? player(v.actor()) + "  →  " + tileName(v.trigger_tile)
                                         : player(v.actor()) + "  •  " + stage(v.phase()))
                         : stage(v.phase());
    label(p, {-91, 61, 182, 25}, status, 14, mint, true);
}
void Table::paintEvent(QPaintEvent *) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.setRenderHint(QPainter::TextAntialiasing);
    QRadialGradient felt(rect().center(), std::max(width(), height()) * .74);
    felt.setColorAt(0, QColor("#176453"));
    felt.setColorAt(1, QColor("#092f30"));
    p.fillRect(rect(), felt);
    if (!frame) {
        label(p, rect(), "Choose a checkpoint to start", 19, foam);
        return;
    }
    p.translate(width() / 2., height() / 2.);
    double z = std::min(width(), height()) / 780.;
    p.scale(z, z);
    p.setBrush(Qt::NoBrush);
    p.setPen(QPen(QColor(162, 242, 206, 38), 1));
    p.drawRoundedRect(QRectF(-383, -383, 766, 766), 14, 14);
    p.drawEllipse(QPointF(0, 0), 249, 249);
    History h(frame->visible);
    for (int j = 3; j >= 0; j--)
        seat(p, j, h);
    center(p);
}
} // namespace desk
