"""Stateful support sessions, category-scoped retrieval and persistent review queue."""
import argparse,json,sqlite3,uuid
from datetime import datetime,timezone
from pathlib import Path
from data_loader import load_knowledge_base
from retrieval import retrieve,rank
from chatbot import FALLBACK

class Support:
    def __init__(self,entries,db):
        self.entries=entries
        self.categories=sorted({e["category"] for e in entries})
        self.category=None
        self.session=str(uuid.uuid4())
        self.db=sqlite3.connect(db)
        self.db.execute("""CREATE TABLE IF NOT EXISTS interactions(
            id INTEGER PRIMARY KEY,session TEXT,created_at TEXT,category TEXT,question TEXT,
            matched_id INTEGER,score REAL,reason TEXT,feedback INTEGER,review_status TEXT NOT NULL DEFAULT 'pending')""")
        self.db.commit()
    def set_category(self,category=None):
        if category is not None and category not in self.categories:raise ValueError("Unknown category")
        self.category=category
    def ask(self,question):
        if not isinstance(question,str) or not question.strip() or len(question)>2000:raise ValueError("Question must contain 1–2000 characters")
        pool=[e for e in self.entries if self.category is None or e["category"]==self.category]
        result,score,reason=retrieve(question,pool)
        suggestions=[{"id":e["id"],"question":e["question"],"category":e["category"]} for _,e in rank(question,pool)[:3]] if result is None else []
        cursor=self.db.execute("INSERT INTO interactions(session,created_at,category,question,matched_id,score,reason,review_status) VALUES(?,?,?,?,?,?,?,?)",
            (self.session,datetime.now(timezone.utc).isoformat(),self.category,question,result["id"] if result else None,score,reason,"answered" if result else "pending"))
        self.db.commit()
        return {"interaction_id":cursor.lastrowid,"answer":result["response"] if result else FALLBACK,
                "source":None if result is None else {"id":result["id"],"question":result["question"],"category":result["category"]},
                "score":score,"reason":reason,"suggestions":suggestions}
    def feedback(self,interaction_id,helpful):
        if type(helpful) is not bool:raise ValueError("Feedback must be true or false")
        cursor=self.db.execute("UPDATE interactions SET feedback=?,review_status=? WHERE id=? AND session=?",
                               (int(helpful),"answered" if helpful else "pending",interaction_id,self.session))
        if cursor.rowcount!=1:raise ValueError("Interaction not found in this session")
        self.db.commit()
    def review(self):
        self.db.row_factory=sqlite3.Row
        return [dict(x) for x in self.db.execute("SELECT id,created_at,category,question,matched_id,score,reason,feedback FROM interactions WHERE review_status='pending' ORDER BY id")]
    def resolve(self,interaction_id):
        cursor=self.db.execute("UPDATE interactions SET review_status='resolved' WHERE id=?",(interaction_id,))
        if cursor.rowcount!=1:raise ValueError("Unknown interaction")
        self.db.commit()
    def close(self):self.db.close()

def main():
    p=argparse.ArgumentParser(description="Local support assistant; questions are saved locally in SQLite.")
    p.add_argument("--db",default="support.db");p.add_argument("--review",action="store_true");p.add_argument("--resolve",type=int)
    a=p.parse_args();bot=Support(load_knowledge_base(),a.db)
    try:
        if a.review:print(json.dumps(bot.review(),indent=2));return
        if a.resolve is not None:bot.resolve(a.resolve);return
        print("Local support session. Commands: :categories, :category NAME, :all, :yes, :no, :quit")
        last=None
        while True:
            q=input("You: ").strip()
            if q==":quit":break
            try:
                if q==":categories":print("\n".join(bot.categories));continue
                if q.startswith(":category "):bot.set_category(q[10:]);continue
                if q==":all":bot.set_category();continue
                if q in {":yes",":no"}:
                    if last is None:raise ValueError("Ask a question first")
                    bot.feedback(last,q==":yes");continue
                response=bot.ask(q);last=response["interaction_id"]
                print(json.dumps(response,indent=2))
            except ValueError as exc:print(str(exc))
    except (EOFError,KeyboardInterrupt):pass
    finally:bot.close()
if __name__=="__main__":main()
