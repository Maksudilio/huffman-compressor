# Huffman File Compressor

A lossless file compressor and decompressor in Python, built on Huffman coding. It builds an optimal prefix-code tree from
byte frequencies, stores the tree in the output file, and restores the original bytes exactly on decompression.

## How it works

1. Count how often each byte value appears (`build_frequency_dict`).
2. Build a Huffman tree from the frequencies (`build_huffman_tree`), so common bytes get shorter codes.
3. Generate a bit string per byte (`get_codes`) and pack the bits into bytes (`compress_bytes`).
4. Serialize the tree (`tree_to_bytes`) and write it, the original size and the packed data to the output file.
5. To decompress, rebuild the tree from the file header (`generate_tree_general`, `generate_tree_postorder`) and decode the bits
   (`decompress_bytes`).

## Usage

Requires Python 3.9 or newer. No third-party packages are needed to run it.

```sh
python src/cli.py compress   photo.bmp            # writes photo.bmp.huf
python src/cli.py decompress photo.bmp.huf -o photo_restored.bmp
```

Or from Python:

```python
from compress import compress_file, decompress_file

compress_file("input.bin", "input.bin.huf")
decompress_file("input.bin.huf", "restored.bin")
```

## Results

Measured, not estimated:

- A 31.2 MB bitmap compressed to **52.6% of its original size (47.4% saved)** and decompressed **byte-for-byte identical**.
- Already-compressed data (such as JPEG) barely shrinks, which is expected for Huffman coding. Random data grows only by the
  small header.
- The tree matches a reference `heapq`-based Huffman implementation on 1,000 random frequency distributions.

## Tests

```sh
pip install -r requirements.txt
pytest
```

The suite includes round-trip tests on text, random and highly repetitive data and on edge cases (empty and single-byte
inputs), property-based tests with [Hypothesis](https://hypothesis.readthedocs.io/), an optimality check against the
reference implementation, and a check that `improve_tree` always reaches the best average code length for a given tree shape. To include the large-file benchmark, point it at any large file:

```sh
PARROT_BMP=/path/to/large.bmp pytest -s
```

## Project layout

```
src/compress.py   compression, decompression, tree building and serialization
src/huffman.py    HuffmanTree class
src/utils.py      bit and byte helpers
src/cli.py        command-line interface
tests/            pytest suite
```

## Credits and license

Portions of the starter code (function signatures, docstrings and the helpers in `utils.py`) were provided by Bogdan Simion
and Dan Zingaro. The code is released under the MIT license; see [LICENSE](LICENSE).
