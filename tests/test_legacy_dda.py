from pathlib import Path

import numpy as np

from dda_py.dda import DDARunner


def test_legacy_runner_delegates_to_current_six_bit_command(tmp_path):
    binary = tmp_path / "run_DDA_AsciiEdf"
    binary.touch()
    input_file = tmp_path / "input.edf"
    input_file.touch()
    runner = DDARunner(str(binary))

    command = runner._make_command(
        str(input_file),
        str(tmp_path / "output"),
        [1, 2],
        select_mask=[1, 0, 0, 0],
    )
    select_index = command.index("-SELECT")
    assert command[select_index + 1 : select_index + 7] == [
        "1",
        "0",
        "0",
        "0",
        "0",
        "0",
    ]
    assert command[command.index("-dm") + 1] == "4"


def test_legacy_output_shape_is_preserved(tmp_path):
    output = tmp_path / "result"
    st_path = Path(f"{output}_ST")
    np.savetxt(
        st_path,
        [[0, 10, 1, 2, 3, 4, 5, 6, 7, 8], [10, 20, 9, 10, 11, 12, 13, 14, 15, 16]],
    )
    values, resolved_path = DDARunner._process_output(output)
    assert resolved_path == st_path
    np.testing.assert_allclose(values, [[2, 10], [6, 14]])
