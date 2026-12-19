"""Tests for origami_rl/training/lab.py: train, save, find and test AIs."""

from origami_rl.training.lab import (
    Conditions, Settings, TrainingRun, delete_model, evaluate_model, list_models, load_agent,
    matching_models, rename_model,
)

TINY = Settings(updates=2, games_per_update=2, eval_every=1, eval_games=2)


def test_a_short_training_saves_an_ai_with_its_conditions(tmp_path):
    conditions = Conditions("razza_only", players=3)
    run = TrainingRun(conditions, TINY, folder=tmp_path)
    run.run()
    assert run.status == "done" and run.update == 2
    assert [u for u, _ in run.tests] == [0, 1, 2] and len(run.curve) == 2
    # point margins: one per test (per opponent) and one per practice update
    assert [u for u, _ in run.margins] == [0, 1, 2] and len(run.curve_margin) == 2
    assert all(set(m) == {"random", "greedy"} for _, m in run.margins)
    [meta] = list_models(tmp_path)
    assert meta["players"] == 3 and meta["variant"] == "razza_only"
    assert matching_models(conditions, tmp_path) == [meta]
    assert matching_models(Conditions("razza_only", 2), tmp_path) == []   # other conditions
    assert matching_models(Conditions("sea_x3", 3), tmp_path) == []
    load_agent(meta, tmp_path)
    result = evaluate_model(meta, games=2, folder=tmp_path)
    assert set(result) == {"random", "greedy"}
    assert list_models(tmp_path)[0]["evaluations"]
    assert set(list_models(tmp_path)[0]["evaluations"][-1]["margins"]) == {"random", "greedy"}
    assert rename_model(meta, "  My   first AI  ", tmp_path) == "My first AI"  # spaces tidied
    assert rename_model(meta, "   ", tmp_path) == "My first AI"   # empty: the name stays
    assert list_models(tmp_path)[0]["name"] == "My first AI"
    assert list_models(tmp_path)[0]["evaluations"]               # nothing else lost
    delete_model(meta, tmp_path)
    assert list_models(tmp_path) == []


def test_a_run_can_be_stopped_in_the_background(tmp_path):
    run = TrainingRun(Conditions("razza_only"), Settings(updates=1000, games_per_update=1,
                                                         eval_every=1000, eval_games=1),
                      folder=tmp_path)
    run.start()
    run.stop()
    run._thread.join(timeout=60)
    assert run.status == "stopped" and run.update < 1000
    assert list_models(tmp_path)  # what it learned so far is kept


def test_self_play_puts_the_learning_network_in_every_other_seat(tmp_path, monkeypatch):
    import origami_rl.training.parallel as parallel
    seen = []
    original = parallel.play_episode

    def spy(env, agent, rng, *args, **kwargs):
        seen.append({seat: opp.network is agent.network for seat, opp in env.opponents.items()})
        return original(env, agent, rng, *args, **kwargs)

    monkeypatch.setattr(parallel, "play_episode", spy)
    run = TrainingRun(Conditions("razza_only", players=3),
                      Settings(updates=1, games_per_update=2, eval_every=1, eval_games=2,
                               practice="self"), folder=tmp_path)
    run.run()
    assert run.status == "done"
    assert seen and all(s == {1: True, 2: True} for s in seen)  # both seats: the AI itself


def test_practising_against_a_saved_ai(tmp_path, monkeypatch):
    import origami_rl.training.parallel as parallel
    conditions = Conditions("razza_only", players=3)
    TrainingRun(conditions, TINY, folder=tmp_path).run()          # AI 1: the teacher
    [teacher] = list_models(tmp_path)
    seen = []
    original = parallel.play_episode

    def spy(env, agent, rng, *args, **kwargs):
        seen.append([opp.network is agent.network or opp.explore for opp in env.opponents.values()])
        return original(env, agent, rng, *args, **kwargs)

    monkeypatch.setattr(parallel, "play_episode", spy)
    student = TrainingRun(conditions, Settings(updates=1, games_per_update=2, eval_every=1,
                                               eval_games=2, practice=f"ai:{teacher['id']}"),
                          folder=tmp_path)
    student.run()
    assert student.status == "done"
    # both opponent seats: a different network (the teacher), playing its best moves
    assert seen and all(s == [False, False] for s in seen)
    assert len(list_models(tmp_path)) == 2


def test_a_practice_ai_must_exist_and_match_the_conditions(tmp_path):
    TrainingRun(Conditions("razza_only", players=2), TINY, folder=tmp_path).run()
    [other] = list_models(tmp_path)
    for practice in ("ai:no-such-ai", f"ai:{other['id']}"):        # missing / 2 players, not 3
        run = TrainingRun(Conditions("razza_only", players=3),
                          Settings(updates=1, games_per_update=1, practice=practice),
                          folder=tmp_path)
        run.run()
        assert run.status.startswith("error")


def test_any_set_of_test_opponents(tmp_path):
    conditions = Conditions("razza_only", players=2)
    TrainingRun(conditions, TINY, folder=tmp_path).run()
    [first] = list_models(tmp_path)
    kinds = ("greedy", f"ai:{first['id']}")                       # no Random, one saved AI
    run = TrainingRun(conditions, Settings(updates=1, games_per_update=2, eval_every=1,
                                           eval_games=2, tests=kinds), folder=tmp_path)
    run.run()
    assert run.status == "done"
    assert all(tuple(result) == kinds for _, result in run.tests)
    second = next(m for m in list_models(tmp_path) if m["id"] != first["id"])
    assert tuple(evaluate_model(second, games=2, folder=tmp_path)) == kinds  # Test: same set by default
    delete_model(first, tmp_path)                                  # its test AI is gone...
    assert tuple(evaluate_model(second, games=2, folder=tmp_path)) == ("greedy",)  # ...skipped


def test_more_workers_give_exactly_the_same_training(tmp_path):
    """Every game has its own seed, so splitting the games over 2 processes (each on its
    own core) changes the speed, never the result."""
    settings = Settings(updates=3, games_per_update=6, eval_every=1, eval_games=5)
    runs = []
    for workers in (1, 2):
        run = TrainingRun(Conditions("sea_x1", 2), settings, folder=tmp_path / str(workers),
                          workers=workers)
        run.run()
        assert run.status == "done", run.status
        runs.append(run)
    one, two = runs
    assert one.curve == two.curve and one.tests == two.tests


def test_the_point_margin_is_mine_minus_the_best_opponent():
    from origami_rl.engine.cards import ALL_CARDS
    from origami_rl.env.origami_env import OrigamiEnv
    env = OrigamiEnv("sea_x1", num_players=3)
    env.reset(seed=0)
    balena, pesce = ALL_CARDS["Balena"], ALL_CARDS["Pesciolino"]
    for player in env.state.players:
        player.collections = [[], []]
    env.state.players[0].collections[0] = [pesce]       # 3 points
    env.state.players[1].collections[0] = [balena]      # more points than the Pesciolino
    env.state.players[2].collections[0] = [pesce]
    from origami_rl.engine.rules import score
    expected = 3 - score(env.state.players[1], env.state)
    assert env.point_margin() == expected < 0


def test_continuing_a_training_adds_updates_to_the_same_ai(tmp_path):
    conditions = Conditions("razza_only", players=2)
    first = TrainingRun(conditions, Settings(updates=3, games_per_update=2, eval_every=1,
                                             eval_games=2), folder=tmp_path)
    first.run()
    [meta] = list_models(tmp_path)
    assert (tmp_path / f"{meta['id']}.last.pt").exists()      # the last version is kept

    more = TrainingRun(conditions, Settings(updates=2, games_per_update=2, eval_every=1,
                                            eval_games=50, learning_rate=0.01,
                                            tests=("greedy",)),
                       folder=tmp_path, resume=meta)
    more.run()
    assert more.status == "done", more.status
    [meta] = list_models(tmp_path)                             # still ONE AI
    assert meta["updates_done"] == 5 and [u for u, _ in meta["curve"]] == [1, 2, 3, 4, 5]
    assert [u for u, _ in meta["tests"]] == [0, 1, 2, 3, 4, 5]
    # the tests are the ones chosen now (the old dots keep theirs)...
    assert set(meta["tests"][2][1]) == {"random", "greedy"}
    assert set(meta["tests"][-1][1]) == {"greedy"} and meta["settings"]["eval_games"] == 50
    # ...the new session's choices are recorded
    assert [s["first_update"] for s in meta["sessions"]] == [1, 4]
    assert meta["sessions"][1]["learning_rate"] == 0.01 and meta["continued_from_last"]
    assert meta["best_update"] in range(0, 6)
    delete_model(meta, tmp_path)
    assert not list(tmp_path.iterdir())                       # every file removed


def test_an_ai_without_a_last_version_continues_from_its_best(tmp_path):
    conditions = Conditions("razza_only", players=2)
    TrainingRun(conditions, TINY, folder=tmp_path).run()
    [meta] = list_models(tmp_path)
    (tmp_path / f"{meta['id']}.last.pt").unlink()              # like the AIs trained before
    more = TrainingRun(conditions, TINY, folder=tmp_path, resume=meta)
    more.run()
    assert more.status == "done" and list_models(tmp_path)[0]["updates_done"] == 4
    assert list_models(tmp_path)[0]["continued_from_last"] is False


def test_the_architecture_is_a_setting_and_is_kept_by_the_saved_ai(tmp_path):
    from origami_rl.agents.policy import PolicyNetwork, count_weights
    from origami_rl.training.lab import architecture, load_agent
    spec = ("dense:8", "gelu", "layernorm", "dense:6", "leakyrelu", "dropout:0.3", "dense:5",
            "sigmoid")
    net = PolicyNetwork(10, 4, spec)
    assert sum(p.numel() for p in net.parameters()) == count_weights(10, 4, spec)
    # the old architecture still has the old layer names, so old AIs load
    assert set(PolicyNetwork(10, 4).state_dict()) == {
        "layers.0.weight", "layers.0.bias", "layers.2.weight", "layers.2.bias",
        "layers.4.weight", "layers.4.bias"}
    conditions = Conditions("razza_only", players=2)
    settings = Settings(updates=2, games_per_update=2, eval_every=1, eval_games=2,
                        network=("dense:16", "tanh", "dropout:0.1", "layernorm"))
    TrainingRun(conditions, settings, folder=tmp_path, workers=2).run()  # in the workers too
    [meta] = list_models(tmp_path)
    spec = ("dense:16", "tanh", "dropout:0.1", "layernorm")
    assert architecture(meta) == spec and load_agent(meta, tmp_path).network.hidden == spec
    # continuing keeps its architecture, whatever the Lab's setting is now
    more = TrainingRun(conditions, Settings(updates=1, network=(256, 256)), folder=tmp_path,
                       resume=meta, workers=1)
    more.run()
    assert more.status == "done" and architecture(list_models(tmp_path)[0]) == spec
    # an AI saved before this setting existed, or with the numbers of yesterday
    old = ("dense:128", "relu", "dense:128", "relu")
    assert architecture({"settings": {}}) == architecture({"settings": {"network": [128, 128]}}) == old


def test_a_test_reports_its_results_while_it_plays(tmp_path):
    conditions = Conditions("razza_only", players=2)
    TrainingRun(conditions, TINY, folder=tmp_path, workers=1).run()
    [meta] = list_models(tmp_path)
    seen = []
    final = evaluate_model(meta, 20, tmp_path, workers=1, kinds=["random", "greedy"],
                           progress=seen.append)
    assert len(seen) == 3 * 2                        # batches of 8: 8, 16, 20 games; 2 opponents
    assert seen[-1]["random"][2] == seen[-1]["greedy"][2] == 20
    assert {k: round(v[0], 6) for k, v in seen[-1].items()} == {
        k: round(v, 6) for k, v in final.items()}


def test_a_series_lists_every_combination_and_trains_them_all(tmp_path):
    from math import comb
    from origami_rl.gui_setup import Settings as GameSettings
    from origami_rl.training.lab import TrainingSeries, count_series, series_conditions
    found, skipped = series_conditions(2, 1, (3,))
    assert len(found) + skipped == count_series(2, 1, (3,)) == comb(9, 2) * 10
    assert len(set(found)) == len(found)                       # no combination twice
    for c in found[:30]:                                       # the start screen's names
        g = GameSettings(players=3, copies={})
        for key in c.variant.split("+")[0][len("families:"):].split(","):
            g.set_family_copies(key.split("=")[0], 1)
        g.characters = set(c.characters)
        assert g.conditions() == c
    assert series_conditions(1, 0, (2,))[0][0].variant == "sea_x1"
    # a tiny real series: the first 2 decks; saved AIs as opponents are replaced
    series = TrainingSeries(series_conditions(1, 0, (2,))[0][:2],
                            Settings(updates=1, games_per_update=2, eval_every=1, eval_games=2,
                                     practice="ai:gone", tests=("ai:gone", "random")),
                            folder=tmp_path)
    assert series.settings.practice == "random" and series.settings.tests == ("random",)
    series.go()
    assert series.status == "done" and len(series.saved) == 2
    metas = sorted(list_models(tmp_path), key=lambda m: m["series"]["index"])
    assert [m["name"] for m in metas] == ["Series 1 #1", "Series 1 #2"]
    assert [m["variant"] for m in metas] == ["sea_x1", "families:farm=1"]
    assert TrainingSeries([], Settings(), folder=tmp_path).number == 2  # the next one


def test_a_series_can_skip_a_share_of_the_combinations_at_random():
    from origami_rl.training.lab import series_conditions, skip_some
    found, _ = series_conditions(2, 0, (2,))                   # 36 decks
    kept = skip_some(found, 30, seed=0)
    assert len(kept) == 36 - round(36 * 0.3) == 25
    assert kept == [c for c in found if c in kept]             # still in their order
    assert kept == skip_some(found, 30, seed=0)                # same seed: same choice
    assert kept != skip_some(found, 30, seed=1)
    assert skip_some(found, 0) == found and len(skip_some(found, 95)) == 2
    assert series_conditions(1, 0, (6,)) == ([], 9)            # one family: too small for 6


def test_a_series_skips_family_sets_character_sets_and_overall_together():
    from origami_rl.training.lab import series_conditions
    every, _ = series_conditions(2, 2, (2,))                     # 36 decks x 45 sets
    chars, _ = series_conditions(2, 2, (2,), skip_characters=50, seed=3)
    sets = {c.characters for c in chars}
    assert len(sets) == 45 - round(45 * 0.5)                      # half the Character sets...
    for s in sets:                                                # ...each with every deck
        assert len([c for c in chars if c.characters == s]) == 36
    fams, _ = series_conditions(2, 2, (2,), skip_families=50, seed=3)
    decks = {c.variant.split("+")[0] for c in fams}
    assert len(decks) == 18 and len(fams) == 18 * 45              # half the decks, all sets
    both, _ = series_conditions(2, 2, (2,), skip_families=50, skip_characters=50, seed=3)
    assert len(both) == 18 * 23                                   # the two together
    assert {c.characters for c in both} == sets                   # (the same choices)
    all3, _ = series_conditions(2, 2, (2,), skip_families=50, skip_characters=50, skip=50,
                                seed=3)
    assert len(all3) == 18 * 23 - round(18 * 23 * 0.5) and set(all3) <= set(both)
    assert len(series_conditions(2, 2, (2,), skip=50)[0]) == len(every) // 2
    assert len(series_conditions(2, 0, (2,), skip_characters=95)[0]) == 36  # 1 set: kept


def test_the_clock_stops_when_a_training_or_a_series_ends(tmp_path):
    import time
    from origami_rl.training.lab import TrainingSeries, series_conditions
    tiny = Settings(updates=1, games_per_update=2, eval_every=1, eval_games=2)
    run = TrainingRun(Conditions("sea_x1"), tiny, folder=tmp_path)
    run.run()
    series = TrainingSeries(series_conditions(1, 0, (2,))[0][:1], tiny, folder=tmp_path)
    series.go()
    first = (run.elapsed, series.elapsed)
    time.sleep(0.3)
    assert (run.elapsed, series.elapsed) == first        # "finished in ..." stays put
    assert run.status == series.status == "done"


def test_a_series_leaves_out_conditions_that_already_have_an_ai(tmp_path):
    from origami_rl.training.lab import TrainingSeries, series_conditions, trained_conditions
    tiny = Settings(updates=1, games_per_update=2, eval_every=1, eval_games=2)
    TrainingRun(Conditions("families:farm=1"), tiny, folder=tmp_path).run()
    trained = trained_conditions(tmp_path)
    assert trained == {Conditions("families:farm=1")}
    plan, _ = series_conditions(1, 0, (2,), trained=trained)
    assert len(plan) == 8 and Conditions("families:farm=1") not in plan
    # one that gets an AI while the series waits is skipped too
    series = TrainingSeries([Conditions("families:farm=1"), Conditions("sea_x1")], tiny,
                            folder=tmp_path)
    series.go()
    assert series.already == 1 and [m["variant"] for m in series.saved] == ["sea_x1"]


def test_a_series_can_use_more_copies_of_the_same_family():
    from origami_rl.gui_setup import Settings as GameSettings
    from math import comb
    from origami_rl.training.lab import count_series, family_deck, family_sets, series_conditions
    # 1 family, up to 3 copies: Sea x1, x2, x3, Farm x1 ... -> 9 x 3 decks
    one = family_sets(1, 3)
    assert len(one) == 27 and {"sea": 3} in one
    found, skipped = series_conditions(1, 0, (2,), max_copies=3)
    assert len(found) + skipped == count_series(1, 0, (2,), 3) == 27
    assert {c.variant for c in found} >= {"sea_x1", "sea_x2", "sea_x3", "families:farm=2"}
    # 2 families, up to 2 copies: every pair, each family 1 or 2 copies (a mix too)
    two = family_sets(2, 2)
    assert len(two) == comb(9, 2) * 4
    assert family_deck(["sea", "farm"], {"sea": 2, "farm": 1}) == "families:sea=2,farm=1"
    assert count_series(2, 1, (3,), 2) == comb(9, 2) * 4 * 10
    # up to 1 copy: exactly as before
    assert series_conditions(2, 0, (2,), max_copies=1) == series_conditions(2, 0, (2,))
    # the names are the start screen's, so the AIs show up under those conditions
    g = GameSettings(players=2, copies={})
    g.set_family_copies("sea", 2)
    g.set_family_copies("farm", 1)
    assert g.deck() == family_deck(["sea", "farm"], {"sea": 2, "farm": 1})


def test_a_series_chooses_its_families_and_characters_from_a_pool():
    from math import comb
    from origami_rl.training.lab import count_series, series_conditions
    fams, chars = {"sea", "sky", "farm"}, {"Ninja", "Geisha", "Monaco", "Nobile"}
    found, skipped = series_conditions(2, 1, (2,), family_pool=fams, character_pool=chars)
    assert len(found) + skipped == count_series(2, 1, (2,), family_pool=fams,
                                                character_pool=chars) == comb(3, 2) * 4
    for c in found:
        used = {part.split("=")[0] for part in c.variant.split("+")[0][9:].split(",")}
        assert used <= fams and len(used) == 2
        assert set(c.characters) <= chars and len(c.characters) == 1
    assert series_conditions(2, 0, (2,), family_pool={"sea"}) == ([], 0)   # only one to pick


def test_linear_learning_rate_decay():
    from origami_rl.training.lab import learning_rate_at
    flat = Settings(learning_rate=0.01)
    assert learning_rate_at(flat, 1, 100) == learning_rate_at(flat, 100, 100) == 0.01
    decay = Settings(learning_rate=0.01, lr_decay=True)
    assert learning_rate_at(decay, 1, 11) == 0.01
    assert abs(learning_rate_at(decay, 6, 11) - 0.0055) < 1e-12
    assert abs(learning_rate_at(decay, 11, 11) - 0.001) < 1e-12


def test_every_learning_rule_trains_and_continues(tmp_path):
    """REINFORCE, actor-critic and PPO, with the extras on; PPO's critic is kept in
    .last.pt and loaded again when the AI is continued (even with another rule)."""
    import torch
    from dataclasses import replace
    conditions = Conditions("razza_only", players=2)
    for i, algorithm in enumerate(("reinforce", "actor_critic", "ppo")):
        folder = tmp_path / algorithm
        settings = replace(TINY, updates=3, games_per_update=4, algorithm=algorithm,
                           normalise=True, entropy_bonus=0.01, past_versions=True,
                           practice="self", seed=i)
        run = TrainingRun(conditions, settings, folder=folder, workers=1)
        run.run()
        assert run.status == "done", run.status
        [meta] = list_models(folder)
        last = torch.load(folder / f"{meta['id']}.last.pt")
        assert ("critic" in last) == (algorithm != "reinforce")
        load_agent(meta, folder)            # the AI itself is an ordinary one
        again = TrainingRun(conditions, replace(settings, algorithm="ppo"), folder=folder,
                            workers=1, resume=meta)
        again.run()
        assert again.status == "done" and again.update == 6


def test_a_new_ai_never_reuses_a_number(tmp_path):
    conditions = Conditions("razza_only", players=2)
    for _ in range(2):
        TrainingRun(conditions, TINY, folder=tmp_path, workers=1).run()
    first, second = list_models(tmp_path)
    delete_model(first, tmp_path)
    TrainingRun(conditions, TINY, folder=tmp_path, workers=1).run()
    names = [m["name"] for m in list_models(tmp_path)]
    assert len(set(names)) == 2 and "AI 3" in names


def test_entropy_ignores_illegal_actions():
    import torch
    from origami_rl.training.reinforce import entropy
    logits = torch.tensor([[0.0, 0.0, 5.0]], requires_grad=True)
    masks = torch.tensor([[1, 1, 0]])
    log_probs = torch.log_softmax(logits.masked_fill(masks == 0, float("-inf")), dim=-1)
    value = entropy(log_probs, masks)
    value.sum().backward()
    assert abs(value.item() - torch.log(torch.tensor(2.0)).item()) < 1e-6
    assert not torch.isnan(logits.grad).any()


def test_better_than_compares_only_the_opponents_in_common():
    from origami_rl.training.lab import better_than
    best = {"greedy": 0.98, "ai:x": 0.76}
    assert not better_than({"ai:x": 0.7}, best)            # only ai:x counts
    assert better_than({"ai:x": 0.8, "start": 0.1}, best)  # "start" never counts...
    assert better_than({"start": 0.6}, {"start": 0.5})     # ...unless it is alone
    assert better_than({"random": 0.1}, best)              # nothing in common: a new best
    assert better_than({"greedy": 0.1}, None)


def test_itself_at_the_start_as_a_test_opponent(tmp_path):
    """Continue with "start" among the tests: it plays its own network as it was when
    the session began (with several workers too); a new AI may use it as well."""
    from dataclasses import replace
    conditions = Conditions("razza_only", players=2)
    TrainingRun(conditions, TINY, folder=tmp_path, workers=1).run()
    [meta] = list_models(tmp_path)
    more = TrainingRun(conditions, replace(TINY, tests=("start", "random")), folder=tmp_path,
                       workers=2, resume=meta)
    more.run()
    assert more.status == "done", more.status
    [meta] = list_models(tmp_path)
    assert set(meta["tests"][-1][1]) == {"start", "random"}
    assert evaluate_model(meta, games=4, folder=tmp_path, workers=1)   # (no "start" there)


def test_a_copy_of_an_ai_can_be_continued_its_own_way(tmp_path):
    from origami_rl.training.lab import clone_model
    conditions = Conditions("razza_only", players=2)
    TrainingRun(conditions, TINY, folder=tmp_path, workers=1).run()
    [original] = list_models(tmp_path)
    copy = clone_model(original, "Copy of AI 1", folder=tmp_path)
    assert copy["id"] != original["id"] and copy["name"] == "Copy of AI 1"
    assert copy["cloned_from"] == original["id"] and copy["curve"] == original["curve"]
    for suffix in (".pt", ".last.pt"):
        assert (tmp_path / f"{copy['id']}{suffix}").read_bytes() == \
            (tmp_path / f"{original['id']}{suffix}").read_bytes()
    TrainingRun(conditions, TINY, folder=tmp_path, workers=1, resume=copy).run()
    by_id = {m["id"]: m for m in list_models(tmp_path)}
    assert by_id[copy["id"]]["updates_done"] == 4 and by_id[original["id"]]["updates_done"] == 2
    load_agent(by_id[copy["id"]], tmp_path)


def test_stop_throws_away_the_update_going_on_and_ends_at_once(tmp_path):
    """Stop in the middle of an update's games: the workers are cut short, the update is
    not made, and the AI is saved as it was after the last finished one."""
    import time
    import torch
    conditions = Conditions("sea_x1", players=2)
    run = TrainingRun(conditions, Settings(updates=1000, games_per_update=200, eval_every=1000,
                                           eval_games=2), folder=tmp_path, workers=2)
    run.start()
    while run.update < 1 and run.active:      # wait for the first update to be done...
        time.sleep(0.05)
    time.sleep(0.3)                            # ...and stop during the next one's games
    asked = time.time()
    run.stop()
    run._thread.join(timeout=60)
    assert run.status == "stopped", run.status
    assert time.time() - asked < 15            # not waiting for 200 games to end
    [meta] = list_models(tmp_path)
    done = meta["updates_done"]
    assert done == run.update and [u for u, _ in meta["curve"]] == list(range(1, done + 1))
    last = torch.load(tmp_path / f"{meta['id']}.last.pt")
    assert set(last) >= {"network", "optimizer"}


def test_a_scheduled_training_starts_by_itself_at_its_time():
    import datetime
    import pygame
    from origami_rl.gui_lab import LabScreen
    from origami_rl.gui_setup import Settings
    pygame.init()
    lab = LabScreen(pygame.Surface((1440, 900)), Settings(), lambda: None)
    started = []
    lab._train_or_stop = lambda: started.append("new")
    lab._schedule("new")
    assert lab.schedule_at > datetime.datetime.now()      # the chosen time is still ahead
    lab._check_schedule()
    assert not started                                     # ...so nothing yet
    lab.schedule_at = datetime.datetime.now() - datetime.timedelta(seconds=1)
    lab._check_schedule()
    assert started == ["new"] and lab.schedule_at is None  # its time came: started, once
    # a series, and one general AI for all, can be scheduled too
    lab._start_series = lambda: started.append("series")
    lab._start_mixed = lambda: started.append("mixed")
    for kind in ("series", "mixed"):
        lab._schedule(kind)
        lab.schedule_at = datetime.datetime.now() - datetime.timedelta(seconds=1)
        lab._check_schedule()
    assert started == ["new", "series", "mixed"]


def test_a_series_with_repeated_families():
    """Repetitions on: n family decks put together, the same family up to k times."""
    from origami_rl.training.lab import count_series, family_sets, series_conditions
    two = {"sea", "farm"}
    assert family_sets(2, 2, two, repeat=True) == [{"sea": 2}, {"sea": 1, "farm": 1}, {"farm": 2}]
    assert family_sets(2, 1, two, repeat=True) == [{"sea": 1, "farm": 1}]   # k = 1: no repeats
    assert family_sets(3, 2, two, repeat=True) == [{"sea": 2, "farm": 1}, {"sea": 1, "farm": 2}]
    # all 9 families, 2 decks: the 36 pairs + 9 doubles; the count matches the list
    assert count_series(2, 0, (2,), 2, repeat=True) == 45
    found, small = series_conditions(2, 0, (2,), 2, repeat=True)
    assert len(found) + small == 45 and found[0].variant == "sea_x2"


def test_the_league_plays_more_against_the_opponents_it_beats_least():
    """Practice "league": the pool, the snapshots, the win rates and the weighted choice."""
    import numpy as np
    import torch
    from types import SimpleNamespace
    from origami_rl.training.lab import LEAGUE_KEEP, League
    league = League()
    assert [m["key"] for m in league.members] == ["self", "greedy"]   # (no Random)
    for update in range(0, 20 * (LEAGUE_KEEP + 2), 20):   # more snapshots than it keeps
        league.add_snapshot(update, {"w": torch.zeros(1)})
    keys = [m["key"] for m in league.members]
    assert len(league.past) == LEAGUE_KEEP and "@0" not in keys and "@180" in keys
    # it beats its oldest snapshot every time and loses to Greedy every time
    seeds = list(range(400))
    picks = {seed: (0 if seed % 2 else "greedy") for seed in seeds}
    games = [SimpleNamespace(final_reward=1.0 if seed % 2 else -1.0) for seed in seeds]
    league.record(picks, seeds, games)
    win = {m["key"]: m["win"] for m in league.members}
    assert win[league.snapshots[0][0]] > 0.99 and win["greedy"] < 0.01 and win["self"] == 0.5
    chosen = list(league.picks(list(range(2000)), np.random.default_rng(0)).values())
    assert "random" not in chosen
    assert chosen.count("greedy") > 10 * chosen.count(0)          # the hard one, far more
    assert set(chosen) >= {"self", "greedy", 0, LEAGUE_KEEP - 1}  # (every member, some games)


def test_a_training_with_a_league(tmp_path):
    """A real (tiny) training against a league, on one core and on two."""
    from dataclasses import replace
    conditions = Conditions("razza_only", players=2)
    for workers in (1, 2):
        settings = replace(TINY, updates=3, games_per_update=6, practice="league")
        run = TrainingRun(conditions, settings, folder=tmp_path / str(workers), workers=workers)
        run.run()
        assert run.status == "done", run.status
        played = sum(m["games"] for m in run.league.members)
        assert played == 3 * 6 and len(run.league.past) == 1   # a snapshot at the start


def test_the_time_to_the_next_test():
    """Tests come every eval_every updates (and after the last): the guess counts the
    updates still to play before the next one, the one being played included."""
    from types import SimpleNamespace
    from origami_rl.training.lab import Settings, next_test, time_to_next_test
    run = SimpleNamespace(settings=Settings(eval_every=10), update=0, target=25,
                          update_seconds=[])
    assert time_to_next_test(run) is None              # nothing to go by yet
    run.update_seconds = [6.0, 6.0, 6.0, 6.0, 60.0]      # (60: an outlier, left out)
    for done, test, seconds in ((3, 10, 42), (10, 20, 60), (19, 20, 6), (21, 25, 24)):
        run.update = done
        assert next_test(run) == test and time_to_next_test(run) == seconds


def test_the_last_version_is_saved_after_every_test(tmp_path, monkeypatch):
    """Not only at the end: a training cut short (game closed, computer asleep) continues
    from its last test, where its curve was saved too."""
    import torch
    from dataclasses import replace
    saved = []
    original = TrainingRun._save_last

    def spy(self, network, optimizer):
        original(self, network, optimizer)
        last = torch.load(tmp_path / f"{self.meta['id']}.last.pt")
        same = all(torch.equal(last["network"][k], v) for k, v in network.state_dict().items())
        on_disk = list_models(tmp_path)[0]["updates_done"]
        saved.append((self.update, same, on_disk))

    monkeypatch.setattr(TrainingRun, "_save_last", spy)
    run = TrainingRun(Conditions("razza_only"), replace(TINY, updates=4, eval_every=2),
                      folder=tmp_path)
    run.run()
    assert run.status == "done"
    # after the tests of updates 2 and 4 (each time the network as it is, with the curve
    # on disk at that same update), and once more at the end
    assert saved == [(2, True, 2), (4, True, 4), (4, True, 4)]
    assert not list(tmp_path.glob("*.tmp"))   # (written whole, then swapped in)


def test_a_training_keeps_the_computer_awake_until_it_ends(tmp_path, monkeypatch):
    """Asked when it starts, given back when it ends: also when it fails."""
    from origami_rl.training import awake
    asked = []
    monkeypatch.setattr(awake, "_set_state", lambda flags: asked.append(flags) or True)
    busy, normal = awake.ES_CONTINUOUS | awake.ES_SYSTEM_REQUIRED, awake.ES_CONTINUOUS
    run = TrainingRun(Conditions("razza_only"), TINY, folder=tmp_path)
    run.run()
    assert run.status == "done" and asked == [busy, normal]
    asked.clear()
    from dataclasses import replace
    broken = TrainingRun(Conditions("razza_only"), replace(TINY, tests=()), folder=tmp_path)
    broken.run()                                   # (no test opponent: an error)
    assert broken.status.startswith("error") and asked == [busy, normal]


def test_continuing_with_new_test_opponents_remeasures_the_best(tmp_path, monkeypatch):
    """A new best must beat the old one against ALL the current tests: when a Continue
    adds opponents, the best version is first tested against them too."""
    from dataclasses import replace
    first = TrainingRun(Conditions("razza_only"), replace(TINY, tests=("greedy",)),
                        folder=tmp_path)
    first.run()
    meta = list_models(tmp_path)[0]
    assert set(meta["best"]) == {"greedy"}
    measured = []
    original = TrainingRun._remeasure_best

    def spy(self, network):
        before = dict(self.best)
        original(self, network)
        measured.append((before, dict(self.best)))

    monkeypatch.setattr(TrainingRun, "_remeasure_best", spy)
    same = TrainingRun(Conditions("razza_only"), replace(TINY, tests=("greedy",)),
                       folder=tmp_path, resume=meta)
    same.run()
    assert measured[-1][0] == measured[-1][1]   # the same tests: nothing re-measured
    meta = list_models(tmp_path)[0]
    more = TrainingRun(Conditions("razza_only"), replace(TINY, tests=("greedy", "random")),
                       folder=tmp_path, resume=meta)
    more.run()
    assert more.status == "done"
    before, after = measured[-1]
    assert set(before) == {"greedy"} and set(after) == {"greedy", "random"}
    assert set(list_models(tmp_path)[0]["best"]) == {"greedy", "random"}
