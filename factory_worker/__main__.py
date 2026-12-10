import argparse
import json
from .workbook import write_import


def main():
    parser=argparse.ArgumentParser(description="Factory worker scheduling extension")
    sub=parser.add_subparsers(dest="command",required=True)
    audit=sub.add_parser("audit");audit.add_argument("workbook");audit.add_argument("--out",required=True)
    test=sub.add_parser("smoke");test.add_argument("--out",required=True);test.add_argument("--episodes",type=int,default=3)
    train=sub.add_parser("train");train.add_argument("model");train.add_argument("--out",required=True)
    train.add_argument("--episodes",type=int,required=True);train.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    if args.command=="audit":
        _,result=write_import(args.workbook,args.out)
    elif args.command=="smoke":
        from .runner import smoke
        result=smoke(args.out,args.episodes)
    else:
        from .runner import train_explicit_model
        result=train_explicit_model(args.model,args.out,args.episodes,args.seed)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
