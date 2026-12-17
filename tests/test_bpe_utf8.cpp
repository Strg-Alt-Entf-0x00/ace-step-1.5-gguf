#include "bpe.h"

#include <iostream>
#include <string>

static bool round_trips(const std::string& input) {
    const auto chunks = gpt2_pre_tokenize(input);
    std::string output;
    for (const auto& chunk : chunks) {
        if (chunk.empty()) {
            return false;
        }
        output += chunk;
    }
    return output == input;
}

int main() {
    const std::string invalid_ansi("\xC0" "s", 2);
    int advance = 0;
    if (utf8_codepoint(invalid_ansi.c_str(), &advance) != 0xFFFD || advance != 1 ||
        !round_trips(invalid_ansi)) {
        std::cerr << "invalid ANSI byte sequence was not safely tokenized\n";
        return 1;
    }

    const std::string valid_utf8("\xC3\x80" "s", 3);
    if (utf8_codepoint(valid_utf8.c_str(), &advance) != 0xC0 || advance != 2 ||
        !round_trips(valid_utf8)) {
        std::cerr << "valid UTF-8 sequence was not safely tokenized\n";
        return 1;
    }

    const std::string truncated_three_byte("\xE2", 1);
    if (utf8_codepoint(truncated_three_byte.c_str(), &advance) != 0xFFFD || advance != 1) {
        std::cerr << "truncated three-byte sequence was not safely rejected\n";
        return 1;
    }

    const std::string truncated_four_byte("\xF0", 1);
    if (utf8_codepoint(truncated_four_byte.c_str(), &advance) != 0xFFFD || advance != 1) {
        std::cerr << "truncated four-byte sequence was not safely rejected\n";
        return 1;
    }
    return 0;
}
