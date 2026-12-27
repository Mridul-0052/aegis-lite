import torch

from aegis.weights import apply_changes, save_changes


def test_changes_survive_a_round_trip(tmp_path):
    torch.manual_seed(0)
    published = torch.nn.Sequential(torch.nn.Linear(5, 3), torch.nn.LayerNorm(3))
    before = {k: v.clone() for k, v in published.state_dict().items()}
    trained = {k: v + 0.01 * torch.randn_like(v) for k, v in before.items()}
    save_changes(before, trained, tmp_path)
    apply_changes(published, tmp_path)
    for name, value in published.state_dict().items():
        largest = (trained[name] - before[name]).abs().max()
        assert (value - trained[name]).abs().max() <= largest / 14 + 1e-6  # half a step
