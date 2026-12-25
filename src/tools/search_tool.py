from tavily import TavilyClient
from src.config.config import settings


client=TavilyClient(
    api_key=settings.tavily_api_key
)


async def tavily_search(query:str)->str:
    try:
        response=await client.search(
            query=query,
            max_results=5,
            search_depth='basic',
            timeout=30
        )
        results=[]
        for i,r in enumerate(response['results'],1):
            title=r.get('title','unknown')
            url=r.get('url','')
            snippet=r.get('content','').strip()
            
            if len(snippet)>300:
                snippet=snippet[:300].rsplit(" ",1)[0]+"..."
            
            results.append(f"{i}. **{title}**\n {url}\n {snippet}")
            
        return "\n\n".join(results)
    except Exception as e:
        print(f"Hotel search error: {e}")
        return {"error": str(e)}