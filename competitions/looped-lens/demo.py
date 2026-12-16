"""Rank Inkling vocabulary IDs from high to low. Only the standard library is needed."""
import argparse
from pathlib import Path
import sys

# A synthetic example of a vocabulary ranking, unrelated to the practice questions.
EXAMPLE = [(152792,' tree'), (0,'!'), (4311,'Tree'), (159524,' Tree'),
           (151683,' cat'), (2494,'cat'), (198,'\n'), (4603,'bird'),
           (22,'7'), (153350,' dog'), (1650,'rain'), (1662,'red'),
           (3904,'blue'), (3357,'fire'), (1638,'light')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', type=int, nargs='*', help='ranked IDs, best first')
    parser.add_argument('--entry', type=Path, default=Path(__file__).resolve().parent/'entry')
    args = parser.parse_args()
    if any(i < 0 or i >= 200058 for i in args.ids):
        parser.error('IDs must be in the range 0 to 200057')
    sys.path.insert(0, str(args.entry.resolve()))
    from lexical_lens import classes, choose
    ranking = args.ids or [idx for idx, _ in EXAMPLE]
    result = choose(ranking, classes())
    if not args.ids:
        names = dict(EXAMPLE)
        print('Synthetic example. No model inference.')
        print('Original top 10', [names[i] for i in ranking[:10]])
        print('Cleaned top 10 ', [names[i] for i in result])
        assert result == [152792,151683,4603,22,153350,1650,1662,3904,3357,1638]
    print('Selected IDs', *result)
    if len(result) < 10:
        print('Supply more ranked IDs to fill the remaining positions.')


if __name__ == '__main__':
    main()
