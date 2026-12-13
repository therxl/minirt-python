# Scene format

UTF-8 `.rt` files, one element per line. Whitespace separates fields;
commas separate vector and RGB components. `#` starts a comment.

| Element | Fields |
| --- | --- |
| A | brightness RGB |
| C | position direction FOV |
| L | position brightness RGB |
| sp | center diameter RGB |
| pl | point normal RGB |
| cy | center axis diameter height RGB |

Exactly one A and C, at least one L; zero or more shapes.
Brightness is in [0, 1], RGB integers in [0, 255], FOV strictly between
0 and 180 degrees. Direction components are in [-1, 1], nonzero vectors
are normalized. Dimensions must be positive and sphere/cylinder radius
must remain positive after dividing diameter by two. All floats must be finite.

See `scenes/` for valid examples and `scenes/bad/` for invalid examples.
