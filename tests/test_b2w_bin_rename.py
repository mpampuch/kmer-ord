"""A bin can be renamed in the bin list before it is exported."""
from kmer_ord.dash.b2w import _bin_name_error, _build_bin_list, rename_bin


def _bins():
    return [
        {"bin_name": "first", "coordinate_system": "pacmap",
         "polygon": [(0, 0), (1, 0), (1, 1)], "filters": {"GC_Content": {"min": 40, "max": None, "cat": []}}},
        {"bin_name": "second", "coordinate_system": "umap",
         "polygon": [(2, 2), (3, 2), (3, 3)], "filters": {}},
    ]


def _find(component, predicate, found=None):
    found = [] if found is None else found
    if predicate(component):
        found.append(component)
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            _find(child, predicate, found)
    elif children is not None and not isinstance(children, str):
        _find(children, predicate, found)
    return found


def test_rename_changes_only_the_name():
    original = _bins()
    renamed, message, changed = rename_bin(_bins(), 0, "  Oligo_bact1  ")

    assert changed
    assert message == "Bin 'first' renamed to 'Oligo_bact1'."
    assert renamed[0]["bin_name"] == "Oligo_bact1"
    for key in ("coordinate_system", "polygon", "filters"):
        assert renamed[0][key] == original[0][key]
    assert renamed[1] == original[1]


def test_duplicate_empty_and_path_names_are_rejected_and_keep_the_old_name():
    for bad in ("second", " second ", "", "   ", "a/b", "a\\b"):
        bins, message, changed = rename_bin(_bins(), 0, bad)
        assert not changed, bad
        assert bins == _bins(), bad
        assert message.startswith("Bin 'first' was not renamed."), bad


def test_same_name_is_not_a_rename_and_gives_no_message():
    bins, message, changed = rename_bin(_bins(), 1, "second")

    assert (bins, message, changed) == (_bins(), "", False)


def test_missing_bin_index_is_reported():
    bins, message, changed = rename_bin(_bins(), 5, "x")

    assert not changed and bins == _bins() and "no longer exists" in message


def test_new_bin_names_follow_the_same_rules():
    assert _bin_name_error("third", ["first", "second"]) is None
    assert "already exists" in _bin_name_error("first", ["first", "second"])
    assert _bin_name_error(None, []) == "Please provide a bin name."
    assert "cannot contain" in _bin_name_error("x/y", [])


def test_bin_list_has_one_editable_name_per_bin():
    component = _build_bin_list(_bins())
    boxes = _find(component, lambda c: isinstance(getattr(c, "id", None), dict)
                  and c.id.get("type") == "bin-name-edit")

    assert [(box.id["index"], box.value) for box in boxes] == [(0, "first"), (1, "second")]
    assert all(box.debounce is True for box in boxes)
