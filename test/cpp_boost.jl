# Boost's headers for a compiled C++ entry that calls `loggamma` or `digamma`: the
# include folder of `boost_jll`, or `RK_CPP_BOOST_INCLUDE` when it is set. A folder
# without them is an error, not a skipped check.
import boost_jll
const CPP_BOOST = let set = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    folder = isempty(set) ? joinpath(boost_jll.artifact_dir, "include") : set
    header = joinpath(folder, "boost", "math", "special_functions", "gamma.hpp")
    isfile(header) || error("no Boost.Math header at $header",
        isempty(set) ? "" : "; RK_CPP_BOOST_INCLUDE names the folder that holds `boost/`")
    folder
end
