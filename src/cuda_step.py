"""Replay the unchanged per-window STAR optimizer update using CUDA graphs."""
import torch


class WindowGraph:
    def __init__(self, model, optimizer, chunk, spectrum, history, coeff_weight, spectrum_weight):
        self.model = model
        self.optimizer = optimizer
        self.parameters = list(model.parameters())
        self.chunk = torch.zeros_like(chunk)
        self.coeff = torch.zeros_like(chunk)
        self.spectrum = torch.zeros_like(spectrum)
        self.history = chunk.new_zeros((history, *chunk.shape))
        self.history_length = history
        self.loss_sum = chunk.new_zeros(())
        self.coeff_weight = coeff_weight
        self.spectrum_weight = spectrum_weight
        model_state = {key: value.clone() for key, value in model.state_dict().items()}
        optim_state = {parameter: {key: value.clone() for key, value in items.items()}
                       for parameter, items in optimizer.state.items()}
        warm_stream = torch.cuda.Stream(device=chunk.device)
        warm_stream.wait_stream(torch.cuda.current_stream(chunk.device))
        with torch.cuda.stream(warm_stream):
            for depth in (history, 0, history):
                self._kernel(depth)
        torch.cuda.current_stream(chunk.device).wait_stream(warm_stream)
        self.graphs = []
        for depth in range(history + 1):
            graph = torch.cuda.CUDAGraph()
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph, stream=warm_stream):
                self._kernel(depth)
            self.graphs.append(graph)
        with torch.no_grad():
            model.load_state_dict(model_state)
            for parameter, items in optimizer.state.items():
                for key, value in items.items():
                    snapshot = optim_state.get(parameter, {}).get(key)
                    if snapshot is None:
                        value.zero_()
                    else:
                        value.copy_(snapshot)
            self.start_sequence()

    def _kernel(self, depth):
        recent = self.history[-depth:] if depth else []
        spectrum, coeff = self.model(self.chunk, recent)
        loss = (self.coeff_weight * (coeff - self.coeff).square().mean()
                + self.spectrum_weight * (spectrum - self.spectrum).square().mean())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters, 5.0)
        self.optimizer.step()
        self.loss_sum.add_(loss.detach())
        if self.history_length:
            self.history.copy_(torch.cat((self.history[1:], coeff.detach()[None]), dim=0))

    def start_sequence(self):
        self.loss_sum.zero_()
        self.history.zero_()

    def update(self, index, chunk, coefficients, reference):
        self.chunk.copy_(chunk)
        self.coeff.copy_(coefficients)
        self.spectrum.copy_(reference)
        self.graphs[min(index, self.history_length)].replay()
