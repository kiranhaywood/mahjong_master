#include "window.hpp"
#include <QHeaderView>
#include <QScrollBar>
namespace desk {
namespace {
QString owners(int mask, int p) {
    QStringList players;
    for (int j = 0; j < 3; j++)
        if (mask & (1 << j))
            players << player((p + j + 1) % 4);
    return players.isEmpty() ? "–" : players.join(" ");
}
QString tiles(Mask m) {
    QStringList list;
    for (int t = 0; t < 34; t++)
        if (m & bit(tile(t)))
            list << tileName(tile(t));
    return list.isEmpty() ? "–" : list.join(" ");
}
QString number(int v) {
    return v < 0 ? "–" : QString::number(v);
}
} // namespace
void Window::features() {
    int row = actions->currentRow();
    if (!viewer || row < 0)
        return;
    int p = seats->currentIndex();
    auto d = viewer->decision(p, selectedAge);
    if (!d || row >= int(d->options.size()))
        return;
    auto &a = d->options[row];
    QString text = QString("<b>%1</b> &nbsp; ID %2 &nbsp; · &nbsp; %3 head")
                       .arg(actionName(a))
                       .arg(a.id)
                       .arg(a.id < 38    ? "Discard"
                            : a.id < 146 ? "Self"
                                         : "Response");
    if (a.id != Nine)
        text += QString("<br>Bonus %1 &nbsp; · &nbsp; Secured yakuhai %2").arg(a.bonus).arg(a.secured);
    if (a.points)
        text += QString(" &nbsp; · &nbsp; Known %1 pts").arg(a.points);
    if (a.id <= ReadyDraw) {
        text += QString("<br>Genbutsu %1 &nbsp; · &nbsp; Suji −3 %2 &nbsp; / &nbsp; +3 %3")
                    .arg(owners(a.safe, p), owners(a.sujiLow, p), owners(a.sujiHigh, p));
        QStringList blocked;
        for (int i = 0; i < 3; i++)
            if (a.blocked & (1 << i))
                blocked << QStringList{"low", "middle", "high"}[i];
        text += "<br>Kabe blocks &nbsp; " + (blocked.isEmpty() ? "–" : blocked.join(", "));
    }
    detail->setText(text);
}
void Window::inspect() {
    if (!viewer || !showInspector->isChecked())
        return;
    int p = seats->currentIndex();
    selectedAge = age->currentIndex();
    const Decision *d = viewer->decision(p, selectedAge);
    if (!d && !selectedAge) {
        selectedAge = 2;
        d = viewer->decision(p, 2);
    }
    detail->clear();
    criticText->clear();
    actions->setRowCount(0);
    if (!d) {
        desc->setText(player(p) + " has no decision here.");
        return;
    }
    QStringList heads;
    int flags = 0;
    for (auto &a : d->options)
        flags |= a.id < 38 ? 1 : a.id < 146 ? 2 : 4;
    if (flags & 1)
        heads << "Discard";
    if (flags & 2)
        heads << "Self";
    if (flags & 4)
        heads << "Response";
    QString text = QString("<b>%1 · %2</b> &nbsp; Hand %3 · Step %4<br>%5 &nbsp; %6")
                       .arg(player(p), selectedAge == 0   ? "Current"
                                       : selectedAge == 1 ? "Last"
                                                          : "Last choice")
                       .arg(d->hand)
                       .arg(d->step)
                       .arg(stage(d->phase), d->forced() ? "· Forced" : ("· " + heads.join(" + ")));
    text += QString("<br>Shanten <b>%1</b>").arg(d->shape);
    if (d->ukeire >= 0)
        text += QString(" &nbsp; %1 ukeire %2<br>Waits &nbsp; %3")
                    .arg(d->phase == AfterDraw || d->phase == AfterRinshan ? "Pre-draw" : "Current")
                    .arg(d->ukeire)
                    .arg(tiles(d->waits));
    desc->setText(text);
    actions->setRowCount(int(d->options.size()));
    int current = 0;
    for (int i = 0; i < int(d->options.size()); i++) {
        auto &a = d->options[i];
        bool chosen = a.id == d->selected;
        QString prefix = chosen ? "✓ " : "  ";
        if (!i && !d->forced())
            prefix += "★ ";
        QStringList cells = {prefix + actionName(a), d->forced() ? "–" : QString::number(a.raw, 'f', 4),
                             QString::number(100 * a.probability, 'f', 2) + "%",
                             a.shanten == -2 ? "–" : QString::number(a.shanten), number(a.ukeire)};
        if (chosen)
            current = i;
        for (int k = 0; k < cells.size(); k++) {
            auto item = new QTableWidgetItem(cells[k]);
            if (k)
                item->setTextAlignment(Qt::AlignCenter);
            if (chosen) {
                item->setBackground(QColor("#ceeae1"));
                item->setForeground(QColor("#0e5746"));
                auto font = item->font();
                font.setBold(true);
                item->setFont(font);
            }
            item->setToolTip(d->forced() ? "Only legal action. No actor inference."
                                         : QString("ID %1 · logit %2 · probability %3")
                                               .arg(a.id)
                                               .arg(a.raw, 0, 'g', 9)
                                               .arg(a.probability, 0, 'g', 9));
            actions->setItem(i, k, item);
        }
    }
    actions->setCurrentCell(current, 0);
    actions->scrollToTop();
    features();
    if (critic->isChecked()) {
        if (selectedAge) {
            criticText->setText("Critic is available at the current decision only.");
            return;
        }
        auto pred = viewer->critic(p, true);
        if (pred) {
            QStringList shares;
            for (int i = 0; i < 4; i++)
                shares << QString("%1 • %2%").arg(i + 1).arg(100 * pred->placement[i], 0, 'f', 1);
            criticText->setText(
                (viewer->settings().arch.privileged ? "<b>Debug · hidden information</b>"
                                                    : "<b>Observable critic</b>") +
                QString(" &nbsp; E[R] %1<br>").arg(pred->value(viewer->settings().ppo), 0, 'f', 3) +
                shares.join(" &nbsp; "));
        }
    }
}
} // namespace desk
