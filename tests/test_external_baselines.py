"""Tests for the external baseline adapters. The one test that loads model weights is skipped when they are not downloaded."""

import pytest

from astprune.baselines.longcodezip import LongCodeZipBaseline, lines_of_output, locate_chunks
from astprune.parse import parse_source


def test_chunks_are_located_by_line(sample_source):
    pf = parse_source(sample_source, "a.py")
    lines = pf.lines
    chunk_a = "\n".join(lines[7:11])       # def top_level ... return total
    chunk_b = "\n".join(lines[13:21])      # @decorator ... return inner() + y
    spans = locate_chunks(pf, [chunk_a, "\n" + chunk_b + "\n", "not in the file at all"])
    assert spans == [(8, 11), (14, 21), None]


def test_output_lines_map_back_in_order(sample_source):
    pf = parse_source(sample_source, "a.py")
    text = "\n".join([pf.lines[7], pf.lines[8], "# ... ", pf.lines[10], "", pf.lines[28]])
    assert lines_of_output(pf, text) == {8, 9, 11, 29}


def test_repeated_lines_are_matched_forward_only():
    pf = parse_source("x = 1\ny = 2\nx = 1\n", "a.py")
    assert lines_of_output(pf, "y = 2\nx = 1") == {2, 3}


def test_unknown_mode_is_rejected():
    try:
        LongCodeZipBaseline(mode="other")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# SweRankEmbed-Small adapter (src/astprune/scorers/swerank.py).

def test_swerank_attention_mask_matches_transformers_4():
    import torch

    from astprune.scorers.swerank import _extended_attention_mask

    model = torch.nn.Linear(2, 2).to(torch.bfloat16)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    ext = _extended_attention_mask(model, mask)
    assert ext.shape == (2, 1, 1, 3) and ext.dtype == torch.bfloat16
    assert ext[0, 0, 0, 0] == 0 and ext[0, 0, 0, 1] == 0
    assert ext[0, 0, 0, 2] == torch.finfo(torch.bfloat16).min and ext[1, 0, 0, 1] < -1e30


def _swerank_weights_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        from astprune.scorers.swerank import MODEL, REVISION

        hit = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION)
        return isinstance(hit, str)
    except Exception:  # noqa: BLE001 - any problem here just means "not available"
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _swerank_weights_cached(), reason="SweRankEmbed-Small weights are not downloaded")
def test_swerank_ranks_the_matching_function_first():
    from astprune.scorers.swerank import SweRankNodeScorer

    source = (
        "def parse_date(text):\n    return datetime.strptime(text, '%Y-%m-%d')\n\n\n"
        "def send_email(to, body):\n    smtp.sendmail(FROM, to, body)\n\n\n"
        "def resize_image(img, width):\n    return img.resize((width, width))\n"
    )
    pf = parse_source(source, "util.py")
    scores = SweRankNodeScorer(device="cpu").score(
        "Emails are sent to the wrong address when the recipient list has one entry", [pf])["util.py"]
    names = [n.name for n in pf.nodes]
    assert len(scores) == len(pf.nodes)
    assert names[int(scores.argmax())] == "send_email"
