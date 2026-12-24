"""HellaSwag scoring on invented items: ending losses match a direct computation."""

import torch
import torch.nn.functional as F

from forge.hellaswag import Item, ending_losses, evaluate
from forge.model import GPT, ModelConfig
from forge.tokenizer import Tokenizer

ITEMS = [
    Item(
        "Mira opened the shed and", ("took out the rake.", "sang to the moon.", "ate a cloud.", "slept."), 0
    ),
    Item("The kettle", ("sang while Tomas read.", "flew away.", "is blue cheese.", "counted to nine."), 0),
]


def test_ending_losses_match_direct_computation(tiny_tokenizer: Tokenizer, tiny_config: ModelConfig) -> None:
    torch.manual_seed(0)
    model = GPT(tiny_config).eval()
    item = ITEMS[0]
    summed, mean = ending_losses(model, tiny_tokenizer, item, torch.device("cpu"))
    ctx = tiny_tokenizer.encode(item.context)
    for k, ending in enumerate(item.endings):
        end = tiny_tokenizer.encode(" " + ending)
        ids = torch.tensor([ctx + end])
        with torch.no_grad():
            logits, _, _ = model(ids[:, :-1])
        token_losses = F.cross_entropy(logits[0], ids[0, 1:], reduction="none")[-len(end) :]
        assert abs(summed[k] - float(token_losses.sum())) < 1e-4
        assert abs(mean[k] - float(token_losses.mean())) < 1e-5


def test_evaluate_picks_the_lowest_loss(tiny_tokenizer: Tokenizer, tiny_config: ModelConfig) -> None:
    torch.manual_seed(0)
    model = GPT(tiny_config)
    preds = list(evaluate(model, tiny_tokenizer, ITEMS, torch.device("cpu")))
    for item, (by_sum, by_mean) in zip(ITEMS, preds, strict=True):
        summed, mean = ending_losses(model, tiny_tokenizer, item, torch.device("cpu"))
        assert summed[by_sum] == min(summed)
        assert mean[by_mean] == min(mean)
