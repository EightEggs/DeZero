# graphviz and DOT language

# pip install graphviz

import graphviz

dot = graphviz.Digraph("G")

dot.node("x", "x", color="gray", style = "filled")
dot.node("y", "y", color="gray", style = "filled")
dot.node("f", "f(x)", shape="box", color="lightblue", style = "filled")
dot.edge("x", "f")
dot.edge("f", "y")

dot.render("step25.gv", view=True)
