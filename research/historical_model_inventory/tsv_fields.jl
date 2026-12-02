# Field encoding shared by the authoritative matrix writer and its gallery.
# Decode in one pass so a literal backslash followed by n stays literal.
tsv_unescape(value) = replace(value,
    "\\t" => "\t", "\\n" => "\n", "\\r" => "\r", "\\\\" => "\\")
tsv_escape(value) = replace(string(value),
    '\\' => "\\\\", '\t' => "\\t", '\n' => "\\n", '\r' => "\\r")
