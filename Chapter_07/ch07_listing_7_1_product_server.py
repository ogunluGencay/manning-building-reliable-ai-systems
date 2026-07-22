"""
Chapter 7 - Listing 7.1: Basic MCP Product Search Server
A FastMCP server that exposes a product catalog search as a tool.

Requirements:
    pip install fastmcp pandas
"""
from fastmcp import FastMCP
import pandas as pd

app = FastMCP("CSV Product Search")             #A
PRODUCTS_DF = pd.read_csv("products.csv")       #B

@app.tool()                                     #C
async def search_products(query: str, max_price: float = None, limit: int = 5):  #D
    """
    Search the product catalog.
    Filters by query and optional price.
    Returns up to `limit` matching results.
    """
    df = PRODUCTS_DF.copy()
    df = df[df["title"].str.contains(query, case=False)]  #E
    if max_price is not None:
        df = df[df["price"] <= max_price]       #F
    df = df[df["available"] == True]            #G
    df = df.head(limit)                         #H
    return df.to_dict(orient="records")         #I

if __name__ == "__main__":
    app.run(transport="sse")
