import numpy as np

from src.data.rle import rle_decode
from src.predict.submission import labels_from_rles, nuclei_labels, submission_rows
from src.utils.metrics import dsb_score


def prob_two_nuclei():
    p = np.full((64, 64), 0.01)
    p[10:25, 10:25] = p[40:55, 30:50] = 0.99
    return p


def test_one_row_per_nucleus_at_native_size():
    shape = (120, 200)                              # non carrée, différente de 64 x 64
    labels = nuclei_labels(prob_two_nuclei(), shape)
    rows = submission_rows("img", labels)
    assert labels.shape == shape and len(rows) == 2
    masks = [rle_decode(r["EncodedPixels"], shape) for r in rows]
    assert not (masks[0] & masks[1]).any()          # aucun pixel dans deux noyaux
    assert np.array_equal(masks[0] | masks[1], labels > 0)


def test_round_trip_gives_perfect_score():
    labels = nuclei_labels(prob_two_nuclei(), (120, 200))
    rles = [r["EncodedPixels"] for r in submission_rows("img", labels)]
    assert dsb_score(labels_from_rles(rles, (120, 200)), labels) == 1.0


def test_empty_prediction_keeps_the_image():
    rows = submission_rows("img", nuclei_labels(np.zeros((8, 8)), (16, 16)))
    assert rows == [{"ImageId": "img", "EncodedPixels": ""}]
