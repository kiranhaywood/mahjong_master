#pragma once
#include "../game.hpp"
namespace mj {
struct ObservableView {
    GameState visible{};
    int self;
    Legal actions;
    ObservableView(const GameState &, int);
};
struct ActorInput {
    float x[96][34], history[4][120][48], match[124], candidate[157][32];
    int indices[157][3]; // zero means absent, normalized tile index plus one otherwise
    PolicyMask mask;
    int length;
};
struct Privileged {
    float x[13][34], scalars[12];
};
void encode(const ObservableView &, ActorInput &);
void privileged(const GameState &, int, Privileged &);
} // namespace mj
