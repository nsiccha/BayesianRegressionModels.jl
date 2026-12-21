# A built RK program splices each child kernel in as a value. Every build
# constructs its own child kernels, so the printed program carries that
# build's value identities (`ValueId(n@m)`). Two builds construct the same
# program when their printed text agrees apart from those identities.
rk_program_text(model) = replace(string(model.program), r"ValueId\(\d+@\d+\)" => "ValueId")
