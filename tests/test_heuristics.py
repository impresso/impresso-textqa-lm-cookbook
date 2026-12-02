from impresso_textqa_lm.heuristics import (
    compression_ratio,
    compute_heuristics,
    detect_hallucinations,
    normalize_text,
)
from impresso_textqa_lm.io import parse_filename_metadata


def test_normalize_french_spacing():
    raw = "Les tonsules d 'Avignon n ’étaient jusque -là qu 'un rêve . Et d' accorder , s' y conformer ."
    expected = "Les tonsules d'Avignon n'étaient jusque-là qu'un rêve. Et d'accorder, s'y conformer."
    assert normalize_text(raw, fix_french_spacing=True) == expected


def test_contiguous_repeat_loop():
    text = "Le Japon, 600 kilomètres à vol d'oiseau du Champ de oiseaux du Champ de oiseaux du Champ de oiseaux du Champ de la Guadeloupe."
    heur = compute_heuristics(text)
    assert heur.repeat_loop_flag is True
    assert heur.repeat_loop_count == 1


def test_repeat_loop_ignores_single_word_stutter_and_two_occurrences():
    stutter = "Gros gros gros gros gros gros gros Angelo, son sentiment de messagerie."
    assert compute_heuristics(stutter).repeat_loop_flag is False
    twice = "du Champ de oiseaux du Champ de oiseaux et puis la Guadeloupe."
    assert compute_heuristics(twice).repeat_loop_flag is False
    three = "le Conseil fédéral le Conseil fédéral le Conseil fédéral a décidé."
    assert compute_heuristics(three).repeat_loop_flag is True


def test_compression_ratio_detects_repetition():
    normal = "Bonjour mesdames et messieurs, voici les nouvelles du jour à Genève et à Paris."
    loop = "Merci beaucoup. " * 40
    assert compression_ratio(loop) > compression_ratio(normal) * 2


def test_detect_french_hallucinations():
    text = "Voici le bulletin. Sous-titrage Société Radio-Canada. Merci d'avoir regardé cette vidéo."
    matches = detect_hallucinations(text)
    assert len(matches) == 2
    heur = compute_heuristics(text)
    assert heur.hallucination_flag is True
    assert heur.hallucination_count == 2


def test_parse_filename_metadata():
    col, year, decade = parse_filename_metadata("RVichy-1942-10-11-a-i0001_unsegmented.txt")
    assert (col, year, decade) == ("RVichy", 1942, 1940)

    col2, year2, decade2 = parse_filename_metadata("j_midi-1995-01-20-a-i0001_unsegmented.txt")
    assert (col2, year2, decade2) == ("j_midi", 1995, 1990)
