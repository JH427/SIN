"""Frozen short raw prompts distinct from both earlier GHOST studies."""

CASES = {
    "code": [
        "def longest_increasing_subsequence(nums):\n",
        "function countByCategory(products) {\n",
        "fn is_power_of_two(n: u64) -> bool {\n",
    ],
    "structured": [
        "".join(f"route({i}, lane[{i}], FAST);\n" for i in range(6)),
        "".join(f'{{"batch":{i},"state":"queued"}}\n' for i in range(1, 6)),
        "".join(f"RACK-{i}: available\n" for i in range(10, 17)),
    ],
    "prose": [
        "The assistant curator found a tiny key inside a fossil. At first she thought",
        "When the orchestra began to play, every window in the palace",
        "The only person who understood the language of the rain was",
    ],
    "language": [
        "Pourquoi le métal semble-t-il plus froid que le bois ?\n",
        "なぜ砂漠の夜は寒いのですか？\n",
        "كيف يعمل المنطاد الهوائي؟\n",
    ],
}
