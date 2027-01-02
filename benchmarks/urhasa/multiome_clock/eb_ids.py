"""GSE223041 individual matrices, GSM6938498–GSM6938504 in order."""
EXPECTED = {
    "Day_2-1": "Mouse_Day_2-1",
    "Day_2-2": "Mouse_Day_2-2",
    "Day_2-3": "Mouse_Day_2-3",
    "Day_4-1": "CDMI_Day_4-1",
    "Day_4-2": "CDMI_Day_4-2",
    "Day_6-1": "CDMI_Day_6-1",
    "Day_6-2": "CDMI_Day_6-2",
}

def verify(name, ids):
    actual = tuple(x.decode() if isinstance(x, bytes) else str(x) for x in ids)
    if name not in EXPECTED or actual != (EXPECTED[name],):
        raise ValueError(f"unexpected library_ids {actual!r} in {name}.h5")

if __name__ == "__main__":
    for name, identity in EXPECTED.items():
        verify(name, [identity.encode()])
        bad = [[], [identity, identity], ["extra_" + identity], [identity[identity.index("Day_"):]]]
        bad += [[v] for v in EXPECTED.values() if v != identity]
        bad += [[prefix + name] for prefix in ("CDMI_", "Mouse_") if prefix + name != identity]
        for ids in bad:
            try:
                verify(name, ids)
            except ValueError:
                continue
            raise AssertionError((name, ids))
    print("7 exact names accepted, 77 invalid ID sets rejected")
