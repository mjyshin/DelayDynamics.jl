#=======================================================#
#= Cross-type constructors for vector-of-vectors types =#
#=======================================================#
#
# TYPE PIRACY: these extend constructors from AbstractGPs (ColVecs, RowVecs)
# and DynamicalSystemsBase (StateSpaceSet) with argument types from the other
# package. This is the same pattern used elsewhere in this codebase (e.g.
# diff(::StateSpaceSet), +(::StateSpaceSet, ::StateSpaceSet)). Revisit if
# upstream packages add conflicting methods.
#
# ColVecs ↔ RowVecs:  one permutedims allocation each way (lazy adjoint looks
#   cheaper but stores non-contiguous memory, hurting all downstream column access).
# Anything ↔ StateSpaceSet:  one allocation (SVector backing always requires copy).

Base.Matrix(cv::ColVecs) = cv.X        # dims × n, already column-major
Base.Matrix(rv::RowVecs) = rv.X        # n × dims, already row-major

ColVecs(rv::RowVecs)      = ColVecs(Matrix(rv.X'))       # one copy → contiguous columns
ColVecs(s::StateSpaceSet) = ColVecs(permutedims(Matrix(s))) # one copy → contiguous columns

RowVecs(cv::ColVecs)      = RowVecs(Matrix(cv.X'))    # one copy → contiguous rows
RowVecs(s::StateSpaceSet) = RowVecs(Matrix(s))

StateSpaceSet(rv::RowVecs) = StateSpaceSet(rv.X)
StateSpaceSet(cv::ColVecs) = StateSpaceSet(Matrix(cv.X'))
