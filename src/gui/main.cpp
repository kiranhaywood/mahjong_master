#include "window.hpp"
#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <iostream>
namespace desk {
void Window::saveShot(const QString &file) {
    repaint();
    require(grab().save(file), "could not save smoke view");
}
void Window::smokeTest(const QString &out) {
    require(viewer && !viewer->hasOptimizer(), "no frozen observer");
    auto initial = viewer->parameters();
    auto path = loadedPath;
    auto date = QFileInfo(path).lastModified();
    require(QDir().mkpath(out), "cannot prepare smoke output");
    auto advance = [&](Pace target) {
        run(target);
        timer.stop();
        for (int n = 0; pace != Still && n < 10000; n++)
            tick();
        require(pace == Still, "playback failed to stop");
    };
    run(Normal);
    run(Still);
    for (int k = 0; k < 6; k++) {
        speeds->setCurrentIndex(k);
        seats->setCurrentIndex(k % 4);
        tick();
        require(!viewer->frame(0).step, "paused state advanced");
    }
    seats->setCurrentIndex(0);
    critic->setChecked(true);
    critic->setChecked(false);
    step();
    start(true);
    for (int k = 0; k < 56; k++)
        step();
    for (int i = 0; i < 4; i++) {
        seats->setCurrentIndex(i);
        if (viewer->decision(i) && !viewer->decision(i)->forced())
            break;
    }
    saveShot(out + "/table.png");
    age->setCurrentIndex(1);
    age->setCurrentIndex(0);
    advance(Hand);
    require(viewer->handOver() && viewer->frame(0).totals.hands == 1, "next hand");
    saveShot(out + "/hand.png");
    seats->setCurrentIndex(3);
    showInspector->setChecked(false);
    showInspector->setChecked(true);
    advance(Finish);
    require(viewer->done(), "incomplete match");
    saveShot(out + "/final.png");
    auto end = viewer->frame(0);
    require(viewer->parameters() == initial && !viewer->hasOptimizer(), "observer altered model");
    auto cfg = viewer->settings();
    cfg.games = 4;
    cfg.evalSeed = loadedSeed;
    cfg.sample = !viewer->isGreedy();
    Network frozen(cfg.arch, cfg.ppo, "cpu", 0);
    frozen.load(path.toStdString(), false);
    Stats st;
    auto cli = play(cfg, frozen, &frozen, nullptr, st, true);
    for (int j = 0; j < 4; j++)
        require(cli.front().scores[j] == end.visible.scores[j], "viewer/CLI score mismatch");
    require(date == QFileInfo(path).lastModified(), "checkpoint changed");
    QPixmap atlas(760, 400);
    atlas.fill(QColor("#103c3c"));
    QPainter painter(&atlas);
    painter.setRenderHint(QPainter::Antialiasing);
    for (int i = 0; i < 37; i++)
        Table::tileFace(painter, tile(i), {12. + (i % 10) * 74, 8. + (i / 10) * 98, 65., 90.});
    painter.end();
    require(atlas.save(out + "/tiles.png"), "tile atlas");
    std::cout << "Qt smoke OK, matching CLI, mode=" << (cfg.sample ? "sample" : "greedy")
              << " hands=" << end.totals.hands << " boundaries=" << end.step << " scores=";
    for (auto score : end.visible.scores)
        std::cout << score * 100 << " ";
    std::cout << std::endl;
}
} // namespace desk
int main(int argc, char **argv) {
    QApplication app(argc, argv);
    app.setApplicationName("Mahjong Master");
    auto args = app.arguments();
    args.removeFirst();
    bool smoke = args.removeAll("--smoke") > 0, sample = args.removeAll("--sample") > 0;
    try {
        if (smoke)
            mj::require(args.size() >= 2, "--smoke needs MODEL and OUTPUT_DIRECTORY");
        auto out = smoke ? args.takeLast() : QString{};
        desk::Window window(args.value(0), args.value(1, "42"), sample, smoke);
        window.show();
        if (smoke)
            QTimer::singleShot(160, &window, [&] {
                try {
                    window.smokeTest(out);
                    app.exit(0);
                } catch (const std::exception &e) {
                    std::cerr << e.what() << std::endl;
                    app.exit(1);
                }
            });
        return app.exec();
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
