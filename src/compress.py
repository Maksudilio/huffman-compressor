"""
Huffman compression and decompression of files: frequency counting, tree
construction, code generation, tree serialization and file I/O.

Portions of this module (function signatures, docstrings and helper code) were
provided as starter code by Bogdan Simion and Dan Zingaro.
"""
from __future__ import annotations

import time

from huffman import HuffmanTree
from utils import *


# ====================
# Functions for compression


def build_frequency_dict(text: bytes) -> dict[int, int]:
    """ Return a dictionary which maps each of the bytes in <text> to its
    frequency.
    >>> d = build_frequency_dict(bytes([65, 66, 67, 66]))
    >>> d == {65: 1, 66: 2, 67: 1}
    True
    """
    freq_dict = {}
    for num in text:
        if num not in freq_dict:
            freq_dict[num] = 1
        else:
            freq_dict[num] += 1
    return freq_dict


def build_huffman_tree(freq_dict: dict[int, int]) -> HuffmanTree:
    """ Return the Huffman tree corresponding to the frequency dictionary
    <freq_dict>.

    Precondition: freq_dict is not empty.

    >>> freq = {2: 6, 3: 4}
    >>> t = build_huffman_tree(freq)
    >>> result = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> t == result
    True
    >>> freq = {2: 6, 3: 4, 7: 5}
    >>> t = build_huffman_tree(freq)
    >>> result = HuffmanTree(None, HuffmanTree(2), \
                             HuffmanTree(None, HuffmanTree(3), HuffmanTree(7)))
    >>> t == result
    True
    >>> import random
    >>> symbol = random.randint(0,255)
    >>> freq = {symbol: 6}
    >>> t = build_huffman_tree(freq)
    >>> any_valid_byte_other_than_symbol = (symbol + 1) % 256
    >>> dummy_tree = HuffmanTree(any_valid_byte_other_than_symbol)
    >>> result = HuffmanTree(None, HuffmanTree(symbol), dummy_tree)
    >>> t.left == result.left or t.right == result.left
    True
    """
    forest = []
    priority = 0
    if len(freq_dict) == 1:
        key = list(freq_dict.keys())[0]
        left = HuffmanTree(key)
        right = HuffmanTree((key + 1) % 256)
        return HuffmanTree(None, left, right)
    else:
        for key in freq_dict:
            tree = HuffmanTree(key)
            forest.append((freq_dict[key], priority, tree))
            priority += 1

        while len(forest) > 1:
            freq_1, priority_1, tree_1 = forest.pop(_build_helper(forest))
            freq_2, priority_2, tree_2 = forest.pop(_build_helper(forest))
            if (freq_1, priority_1) <= (freq_2, priority_2):
                left = tree_1
                right = tree_2
            else:
                left = tree_2
                right = tree_1
            new_huff_tree = HuffmanTree(None, left, right)
            forest.append((freq_1 + freq_2, priority, new_huff_tree))
            priority += 1
        return forest[0][2]


def _build_helper(lst: list[tuple]) -> int:
    min_index = 0
    for i in range(1, len(lst)):
        if (lst[i][0] < lst[min_index][0]) \
                or (lst[i][0] == lst[min_index][0]
                    and lst[i][1] < lst[min_index][1]):
            min_index = i
    return min_index


def get_codes(tree: HuffmanTree) -> dict[int, str]:
    """ Return a dictionary which maps symbols from the Huffman tree <tree>
    to codes.

    >>> tree = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> d = get_codes(tree)
    >>> d == {3: "0", 2: "1"}
    True
    """
    if tree is None:
        return {}
    return _get_codes_helper(tree, '')


def _get_codes_helper(branch: HuffmanTree, path: str) -> dict[int, str]:
    if branch is None:
        return {}
    elif branch.symbol is not None:
        return {branch.symbol: path}
    codes = {}
    if branch.left:
        codes.update(_get_codes_helper(branch.left, path + '0'))
    if branch.right:
        codes.update(_get_codes_helper(branch.right, path + '1'))
    return codes


def number_nodes(tree: HuffmanTree) -> None:
    """ Number internal nodes in <tree> according to postorder traversal. The
    numbering starts at 0.

    >>> left = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> right = HuffmanTree(None, HuffmanTree(9), HuffmanTree(10))
    >>> tree = HuffmanTree(None, left, right)
    >>> number_nodes(tree)
    >>> tree.left.number
    0
    >>> tree.right.number
    1
    >>> tree.number
    2
    """
    if tree is None or (tree.symbol is None and tree.left
                        is None and tree.right is None):
        return
    _number_nodes_helper(tree, 0)


def _number_nodes_helper(branch: HuffmanTree, num: int) -> int:
    if branch is None or branch.symbol is not None:
        return num

    num = _number_nodes_helper(branch.left, num)
    num = _number_nodes_helper(branch.right, num)

    branch.number = num
    num += 1
    return num


def avg_length(tree: HuffmanTree, freq_dict: dict[int, int]) -> float:
    """ Return the average number of bits required per symbol, to compress the
    text made of the symbols and frequencies in <freq_dict>, using the Huffman
    tree <tree>.

    The average number of bits = the weighted sum of the length of each symbol
    (where the weights are given by the symbol's frequencies), divided by the
    total of all symbol frequencies.

    >>> freq = {3: 2, 2: 7, 9: 1}
    >>> left = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> right = HuffmanTree(9)
    >>> tree = HuffmanTree(None, left, right)
    >>> avg_length(tree, freq)  # (2*2 + 7*2 + 1*1) / (2 + 7 + 1)
    1.9
    """
    codes = get_codes(tree)
    freq_times_codes = 0
    freq_sum = 0
    for key in freq_dict:
        if key in codes:
            freq_times_codes += freq_dict[key] * len(codes[key])
            freq_sum += freq_dict[key]
    if freq_sum:
        result = freq_times_codes / freq_sum
        return result
    return 0


def compress_bytes(text: bytes, codes: dict[int, str]) -> bytes:
    """ Return the compressed form of <text>, using the mapping from <codes>
    for each symbol.

    >>> d = {0: "0", 1: "10", 2: "11"}
    >>> text = bytes([1, 2, 1, 0])
    >>> result = compress_bytes(text, d)
    >>> result == bytes([184])
    True
    >>> [byte_to_bits(byte) for byte in result]
    ['10111000']
    >>> text = bytes([1, 2, 1, 0, 2])
    >>> result = compress_bytes(text, d)
    >>> [byte_to_bits(byte) for byte in result]
    ['10111001', '10000000']
    """
    bits_str = ''
    bits_list = []
    bytes_list = []
    for num in text:
        bits_str += codes[num]
    divisible = len(bits_str) % 8
    if divisible != 0:
        val = len(bits_str) // 8
        bits_str += '0' * ((val + 1) * 8 - len(bits_str))
    for part in range(0, len(bits_str), 8):
        bits_list.append(bits_str[part:part + 8])
    for bit in bits_list:
        bytes_list.append(bits_to_byte(bit))
    return bytes(bytes_list)


def tree_to_bytes(tree: HuffmanTree) -> bytes:
    """ Return a bytes representation of the Huffman tree <tree>.
    The representation should be based on the postorder traversal of the tree's
    internal nodes, starting from 0.

    Precondition: <tree> has its nodes numbered.

    >>> tree = HuffmanTree(None, HuffmanTree(3, None, None), \
    HuffmanTree(2, None, None))
    >>> number_nodes(tree)
    >>> list(tree_to_bytes(tree))
    [0, 3, 0, 2]
    >>> left = HuffmanTree(None, HuffmanTree(3, None, None), \
    HuffmanTree(2, None, None))
    >>> right = HuffmanTree(5)
    >>> tree = HuffmanTree(None, left, right)
    >>> number_nodes(tree)
    >>> list(tree_to_bytes(tree))
    [0, 3, 0, 2, 1, 0, 0, 5]
    >>> tree = build_huffman_tree(build_frequency_dict(b"helloworld"))
    >>> number_nodes(tree)
    >>> list(tree_to_bytes(tree))\
            #doctest: +NORMALIZE_WHITESPACE
    [0, 104, 0, 101, 0, 119, 0, 114, 1, 0, 1, 1, 0, 100, 0, 111, 0, 108,\
    1, 3, 1, 2, 1, 4]
    """
    lst = _tree_to_bytes_helper(tree)
    return bytes(lst)


def _tree_to_bytes_helper(branch: HuffmanTree) -> list:
    if branch is None:
        return []
    elif branch.symbol is not None:
        return []

    values = []
    values.extend(_tree_to_bytes_helper(branch.left))
    values.extend(_tree_to_bytes_helper(branch.right))

    if branch.left.symbol is not None:
        values.extend([0, branch.left.symbol])
    else:
        values.extend([1, branch.left.number])
    if branch.right.symbol is not None:
        values.extend([0, branch.right.symbol])
    else:
        values.extend([1, branch.right.number])
    return values


def compress_file(in_file: str, out_file: str) -> None:
    """ Compress contents of the file <in_file> and store results in <out_file>.
    Both <in_file> and <out_file> are string objects representing the names of
    the input and output files.

    Precondition: The contents of the file <in_file> are not empty.
    """
    with open(in_file, "rb") as f1:
        text = f1.read()
    freq = build_frequency_dict(text)
    tree = build_huffman_tree(freq)
    codes = get_codes(tree)
    number_nodes(tree)
    print("Bits per symbol:", avg_length(tree, freq))
    result = (tree.num_nodes_to_bytes() + tree_to_bytes(tree)
              + int32_to_bytes(len(text)))
    result += compress_bytes(text, codes)
    with open(out_file, "wb") as f2:
        f2.write(result)


# ====================
# Functions for decompression

def generate_tree_general(node_lst: list[ReadNode],
                          root_index: int) -> HuffmanTree:
    """ Return the Huffman tree corresponding to node_lst[root_index].
    The function assumes nothing about the order of the tree nodes in the list.

    >>> lst = [ReadNode(0, 5, 0, 7), ReadNode(0, 10, 0, 12), \
    ReadNode(1, 1, 1, 0)]
    >>> generate_tree_general(lst, 2)
    HuffmanTree(None, HuffmanTree(None, HuffmanTree(10, None, None), \
HuffmanTree(12, None, None)), \
HuffmanTree(None, HuffmanTree(5, None, None), HuffmanTree(7, None, None)))
    """
    if len(node_lst) == 0:
        return HuffmanTree()
    if root_index < 0 and len(node_lst) or root_index >= len(node_lst):
        return HuffmanTree()
    if node_lst[root_index].l_type == 1:
        huffman_left = generate_tree_general(
            node_lst, node_lst[root_index].l_data)
    else:
        huffman_left = HuffmanTree(node_lst[root_index].l_data)
    if node_lst[root_index].r_type == 1:
        huffman_right = generate_tree_general(
            node_lst, node_lst[root_index].r_data)
    else:
        huffman_right = HuffmanTree(node_lst[root_index].r_data)
    huffman_main = HuffmanTree(None, huffman_left, huffman_right)
    return huffman_main


def generate_tree_postorder(node_lst: list[ReadNode],
                            root_index: int) -> HuffmanTree:
    """ Return the Huffman tree corresponding to node_lst[root_index].
    The function assumes that the list represents a tree in postorder.

    >>> lst = [ReadNode(0, 5, 0, 7), ReadNode(0, 10, 0, 12), \
    ReadNode(1, 0, 1, 0)]
    >>> generate_tree_postorder(lst, 2)
    HuffmanTree(None, HuffmanTree(None, HuffmanTree(5, None, None), \
HuffmanTree(7, None, None)), \
HuffmanTree(None, HuffmanTree(10, None, None), HuffmanTree(12, None, None)))
    """
    stack = []
    for node in node_lst:
        if node.r_type == 0:
            right_huffman = HuffmanTree(node.r_data)
        else:
            right_huffman = stack.pop()
        if node.l_type == 0:
            left_huffman = HuffmanTree(node.l_data)
        else:
            left_huffman = stack.pop()
        stack.append(HuffmanTree(None, left_huffman, right_huffman))
    root_index = 0
    return stack[root_index]


def decompress_bytes(tree: HuffmanTree, text: bytes, size: int) -> bytes:
    """ Use Huffman tree <tree> to decompress <size> bytes from <text>.

    >>> tree = build_huffman_tree(build_frequency_dict(b'helloworld'))
    >>> number_nodes(tree)
    >>> decompress_bytes(tree, \
             compress_bytes(b'helloworld', get_codes(tree)), len(b'helloworld'))
    b'helloworld'
    """
    if size <= 0:
        return b""
    if tree is None:
        return b""
    if text == b"":
        return b""
    if not isinstance(text, bytes):
        raise TypeError("Compressed text must be bytes.")

    bit_str = ''.join(f"{char:08b}" for char in text)
    for byte in text:
        bit_str += f"{byte:08b}"
    decoded_bytes = []
    current_node = tree
    for bit in bit_str:
        if bit == '0':
            current_node = current_node.left
        else:
            current_node = current_node.right
        if current_node.symbol is not None:
            decoded_bytes.append(current_node.symbol)
            current_node = tree
            if len(decoded_bytes) == size:
                break
    return bytes(decoded_bytes)


def decompress_file(in_file: str, out_file: str) -> None:
    """ Decompress contents of <in_file> and store results in <out_file>.
    Both <in_file> and <out_file> are string objects representing the names of
    the input and output files.

    Precondition: The contents of the file <in_file> are not empty.
    """
    with open(in_file, "rb") as f:
        num_nodes = f.read(1)[0]
        buf = f.read(num_nodes * 4)
        node_lst = bytes_to_nodes(buf)
        # use generate_tree_general or generate_tree_postorder here
        tree = generate_tree_general(node_lst, num_nodes - 1)
        size = bytes_to_int(f.read(4))
        with open(out_file, "wb") as g:
            text = f.read()
            g.write(decompress_bytes(tree, text, size))


# ====================
# Other functions

def improve_tree(tree: HuffmanTree, freq_dict: dict[int, int]) -> None:
    """ Improve the tree <tree> as much as possible, without changing its shape,
    by swapping nodes. The improvements are with respect to the dictionary of
    symbol frequencies <freq_dict>.

    >>> left = HuffmanTree(None, HuffmanTree(99, None, None), \
    HuffmanTree(100, None, None))
    >>> right = HuffmanTree(None, HuffmanTree(101, None, None), \
    HuffmanTree(None, HuffmanTree(97, None, None), HuffmanTree(98, None, None)))
    >>> tree = HuffmanTree(None, left, right)
    >>> freq = {97: 26, 98: 23, 99: 20, 100: 16, 101: 15}
    >>> avg_length(tree, freq)
    2.49
    >>> improve_tree(tree, freq)
    >>> avg_length(tree, freq)
    2.31
    """
    leaves = _leaves_with_depth(tree)
    # shallowest leaves first; the sort is stable so equal depths keep their order
    leaves.sort(key=lambda pair: pair[0])
    symbols = [leaf.symbol for _, leaf in leaves]
    # most frequent symbols first; stable, so equal frequencies keep their order
    symbols.sort(key=lambda sym: -freq_dict[sym])
    for (_, leaf), symbol in zip(leaves, symbols):
        leaf.symbol = symbol


def _leaves_with_depth(tree: HuffmanTree) -> list[tuple[int, HuffmanTree]]:
    """ Return a list of (depth, leaf) pairs for every leaf of <tree>. """
    result = []
    stack = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        if node is None:
            continue
        if node.symbol is not None:
            result.append((depth, node))
        else:
            stack.append((node.right, depth + 1))
            stack.append((node.left, depth + 1))
    return result


if __name__ == "__main__":
    import doctest

    doctest.testmod()
