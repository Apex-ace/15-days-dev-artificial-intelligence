"""MovieMate menu and command-line recommender."""
import argparse
import json
from pathlib import Path
from config import DATA_FILE,MODEL_FILE
from artifacts import load_model
from recommender import available_genres,recommend_movies,recommend_text,search_movie,Filters
from train import train

def display_movies(movies):
    columns=["movie_id","title","release_year","genres","rating"]
    if "score" in movies:
        columns+=["score"]
    print(movies[columns].to_string(index=False))

def menu(model):
    movies=model.movies
    while True:
        print("\nMOVIEMATE\n1. Display Movies\n2. Search Movie\n3. Get Movie Recommendations\n4. Display Available Genres\n5. Exit\n6. Recommend From Plot")
        choice=input("Choose: ").strip()
        if choice=="5":
            return
        if choice=="1":
            display_movies(movies.head(20))
        elif choice=="4":
            print(", ".join(available_genres(movies)))
        elif choice=="2":
            results=search_movie(movies,input("Title or fragment: "))
            if results.empty:
                print("No matching titles.")
            else:
                display_movies(results)
        elif choice=="3":
            ids=[x.strip() for x in input("Movie ID(s), comma-separated: ").split(",") if x.strip()]
            try:
                out=recommend_movies(model,ids)
                display_movies(out) if not out.empty else print("No matching recommendations.")
            except ValueError as exc:
                print(exc)
        elif choice=="6":
            out=recommend_text(model,input("Describe the story you want: "))
            display_movies(out) if not out.empty else print("No matching recommendations.")
        else:
            print("Invalid choice.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command")
    t=sub.add_parser("train")
    t.add_argument("--artifact",type=Path,default=MODEL_FILE)
    t.add_argument("--data",type=Path,default=DATA_FILE)
    for command in ("recommend","plot","search","evaluate"):
        s=sub.add_parser(command)
        s.add_argument("--artifact",type=Path,default=MODEL_FILE)
        s.add_argument("--data",type=Path,default=DATA_FILE)
        if command=="search":
            s.add_argument("--title",required=True)
        if command in ("recommend","plot"):
            if command=="recommend":
                s.add_argument("--ids",nargs="+",required=True)
            else:
                s.add_argument("--text",required=True)
            s.add_argument("--top-k",type=int,default=5)
            s.add_argument("--genre")
            s.add_argument("--language")
            s.add_argument("--year-min",type=int)
            s.add_argument("--year-max",type=int)
            s.add_argument("--min-rating",type=float)
            s.add_argument("--max-duration",type=int)
            s.add_argument("--quality-weight",type=float,default=0.)
    args=p.parse_args()
    try:
        if args.command=="train":
            train(args.data,args.artifact)
            return
        model,metadata=load_model(getattr(args,"artifact",MODEL_FILE),getattr(args,"data",DATA_FILE))
        if args.command is None:
            menu(model)
        elif args.command=="evaluate":
            print(json.dumps(metadata,indent=2))
        elif args.command=="search":
            display_movies(search_movie(model.movies,args.title))
        else:
            filters=Filters(args.genre,args.language,args.year_min,args.year_max,args.min_rating,args.max_duration)
            if args.command=="recommend":
                out=recommend_movies(model,args.ids,args.top_k,filters,args.quality_weight)
            else:
                out=recommend_text(model,args.text,args.top_k,filters,args.quality_weight)
            print(out.to_json(orient="records",indent=2))
    except (OSError,ValueError,EOFError,KeyboardInterrupt) as exc:
        p.exit(1,f"Cannot continue: {exc or 'input cancelled'}\n")

if __name__=="__main__":
    main()
