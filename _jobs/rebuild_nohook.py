import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "hermes-skill" / "scripts"))
import episode_producer as ep


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild through the shared producer without a hook")
    parser.add_argument("chapter", nargs="?", type=int, default=1)
    args = parser.parse_args(argv)
    result = ep.produce_episode(args.chapter, preserve=True, hook_enabled=False,
                                prepare_services=True, reset_stop=True, requested_at=time.time())
    return 0 if result else 1


if __name__ == "__main__":
    sys.exit(main())
