"""Write the tokenizer test texts into the given directory."""
import os, random, sys
out = sys.argv[1]
c = {}
c["code.txt"] = 'def fib(n: int) -> list[int]:\n\ta, b = 0, 1\n    return [a for _ in range(n)]  # O(n)\n\n\nclass Foo(Bar):\n    x = "\\n\\t escaped" + r\'\\d{3}\'\n#include <vector>\nstd::vector<std::pair<int,int>> v{{1,2}}; if (a>=b && c!=d) { e <<= 3; }\n        \t  \n\r\nCONSTANT_NAME = 0xDEADBEEF; price = 1234567.89e-10\n'
c["cjk.txt"] = "请用中文解释一下什么是缓存。今天是2026年12月11日，价格为￥1,234。\n日本語のテキスト：カタカナとひらがな、漢字。\n한국어 테스트 문장입니다.\n全角ＡＢＣ１２３　空格\n"
c["unicode.txt"] = "café naïve cafe\u0301 Ångström Å\u030a — “quotes” ‘single’ … 👩‍👩‍👧‍👦 🇦🇺 ✅\u00a0nbsp\u200bzwsp\nΕλληνικά Русский العربية हिन्दी ไทย\nI'm you're THEY'LL we'd it's\n"
c["chat.txt"] = (
    "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    '{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}\n'
    "</tools><|im_end|>\n<|im_start|>user\nOpen src/main.rs and fix the bug.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nI should read the file first.\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\nfn main() { println!(\"{}\", 1/0); }\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n")
c["media.txt"] = "<|vision_start|><|image_pad|><|vision_end|>Describe.<|endoftext|><|im_end|><|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>\n<|not_a_token|> < |im_start| > <tool_cal\n"
rng = random.Random(7)
pool = ["a", "B", "Z", "é", " ", " ", "  ", "\n", "\t", "\r", "1", "9", "_", "-", ".", ",", "'", "s", "t", "ll", "(", ")", "{", "}", "=", "+", "/", "\\", "中", "の", "한", "😀", "\u0301", "\u3000", "<", ">", "|", "#", "@", "the", "ing", "http://"]
c["fuzz.txt"] = "".join(rng.choice(pool) for _ in range(60000))
for name, text in c.items():
    with open(os.path.join(out, name), "w", encoding="utf-8", newline="") as f:
        f.write(text)
