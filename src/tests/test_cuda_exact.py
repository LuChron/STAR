import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class GraphOptimizerTests(unittest.TestCase):
    def test_graph_keeps_window_order_and_adam_step_count(self):
        from cuda_step import WindowGraph

        torch.manual_seed(321)
        layer_a = TinyModel().cuda()
        layer_b = TinyModel().cuda()
        layer_b.load_state_dict(layer_a.state_dict())
        adam_a = torch.optim.Adam(layer_a.parameters(), lr=0.0002, capturable=True)
        adam_b = torch.optim.Adam(layer_b.parameters(), lr=0.0002, capturable=True)
        points = torch.randn(7, 3, 8, device="cuda")
        targets = torch.randn_like(points)
        prior = []
        graph = WindowGraph(layer_b, adam_b, points[0], targets[0, 0], 2, 0.1, 0.9)
        graph.start_sequence()
        for i, (point, y) in enumerate(zip(points, targets)):
            out, z = layer_a(point, torch.stack(prior[-2:]) if prior else [])
            prior.append(z.detach())
            loss = .1 * (z - y).square().mean() + .9 * (out - y[0]).square().mean()
            adam_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer_a.parameters(), 5.)
            adam_a.step()
            graph.update(i, point, y, y[0])
        for lhs, rhs in zip(layer_a.parameters(), layer_b.parameters()):
            torch.testing.assert_close(lhs, rhs, rtol=2e-5, atol=2e-6)
            self.assertEqual(adam_b.state[rhs]["step"].item(), adam_a.state[lhs]["step"].item())


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)
        self.context = torch.nn.Linear(8, 8)

    def forward(self, chunk, previous):
        coeff = self.linear(chunk)
        if len(previous):
            return self.context(previous.mean((0, 1))) + coeff.mean(0), coeff
        return coeff.mean(0), coeff
