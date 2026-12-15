def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    dot_product = arrow[0] * direction[0] + arrow[1] * direction[1]
    direction_length = (direction[0]**2 + direction[1]**2) ** 0.5
    return dot_product / direction_length