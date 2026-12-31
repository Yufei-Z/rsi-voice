"""Text edit distance shared by the offline fixtures and corpus scorer."""


def distance(left, right):
    """Levenshtein distance, including an empty or missing hypothesis."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, x in enumerate(left, 1):
        current = [i]
        for j, y in enumerate(right, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]
