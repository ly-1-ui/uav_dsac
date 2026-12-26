"""Train the reward-switching CSAC baselines A (joint actor) and C (two actors)."""

from pathlib import Path

from train_masac import train, training_parser


def main():
    parser = training_parser(__doc__)
    parser.add_argument("--baseline", type=str.upper, choices=("A", "C"), required=True)
    args = parser.parse_args()
    args.single_actor = args.baseline == "A"
    if args.output is None:
        args.output = Path("runs") / f"csac_{args.baseline.lower()}_seed{args.seed}"
    train(args, switch_reward=True)


if __name__ == "__main__":
    main()
