"""Third-party code, vendored unmodified.

``csi_dump_parsing.py`` is the LG on-board presence detector -- a live tool that arms the radio, reads
/proc/net/wlan/csi_data and prints "+"/"-"; ``scripts/lg_detect_replay.py`` drives it over a recorded capture instead
(the LG PoC comparison of the final deck). It is kept BYTE FOR BYTE as received: fixes belong upstream, or in the adapter
that calls it.

The detector requires NUMPY 1.x, which is why ``.venv-board`` exists. Its TLV length arithmetic shifts a ``uint8`` left
by 8: NumPy 1.x promotes to int and yields 512 for the CSI tags, NumPy 2.x (NEP 50) keeps it ``uint8`` and yields 0,
whereupon the walk desynchronises at the first CSI field and produces frames with zeroed imaginary parts rather than an
error. The board runs 1.26.4. Create the venv with::

    uv venv --python 3.12 .venv-board
    VIRTUAL_ENV=.venv-board uv pip install numpy==1.26.4
"""
