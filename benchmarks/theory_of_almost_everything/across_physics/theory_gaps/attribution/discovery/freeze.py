"""Compile the survey from the learned monomials before generating data."""
import json
from pathlib import Path
from san.hasa.urhasa.replay import inverse, probes


def main():
    writer = inverse()
    packet = writer.encode()
    print(writer.rules)
    survey = dict(effects=writer.rules, bits=len(packet), packet=list(packet),
                  words=probes(7), settings=len(probes(7)))
    Path("survey.json").write_text(json.dumps(survey,indent=1)+"\n")


if __name__ == "__main__":
    main()
