"""Exact check of the closed forms of det Z(q), Z = (q^{d(x,y)}), on small graphs: trees, even and odd cycles,
K_{a,b}, the Cartesian product P3 x C4 and the full subdivision of K4. Determinants are computed at rational points
and interpolated (exact). Run: python3 growth_note/check_closed_forms.py
"""
import sympy as sp, networkx as nx
from fractions import Fraction as F
q=sp.symbols('q')
def detpoly(G):
    G=nx.convert_node_labels_to_integers(G); D=dict(nx.all_pairs_shortest_path_length(G)); n=len(G)
    deg=sum(D[i][j] for i in range(n) for j in range(n))
    pts=[sp.Rational(k+1,deg+3) for k in range(deg+1)]
    vals=[sp.Matrix(n,n,lambda i,j:x**D[i][j]).det(method='bareiss') for x in pts]
    return sp.expand(sp.interpolate(list(zip(pts,vals)),q))
def same(a,b): return sp.expand(a-b)==0
for G in [nx.path_graph(5),nx.star_graph(4),nx.random_labeled_tree(7,seed=1)]:
    assert same(detpoly(G),(1-q**2)**(len(G)-1)); print('OK tree',len(G),flush=True)
for m in (2,3,4):
    d=detpoly(nx.cycle_graph(2*m)); z=sp.exp(sp.pi*sp.I/m)
    for v in (sp.Rational(3,7),sp.Rational(-2,5)):
        p=1
        for k in range(2*m): p*=(1-v**2)*(1-(-1)**k*v**m)/((1-z**k*v)*(1-z**(-k)*v))
        assert abs(complex(sp.N(p,30))-float(d.subs(q,v)))<1e-12
    print('OK C',2*m,sp.factor(d),flush=True)
for m in (1,2,3,4):
    d=detpoly(nx.cycle_graph(2*m+1)); s=1+2*sum(q**j for j in range(1,m+1))
    assert sp.rem(sp.Poly(d,q),sp.Poly(s,q)).is_zero; print('OK C',2*m+1,sp.factor(d),flush=True)
for a,b in [(1,3),(2,2),(2,3),(3,3),(2,4),(3,4)]:
    assert same(detpoly(nx.complete_bipartite_graph(a,b)),(1-q**2)**(a+b-2)*(q**2-1)*((a-1)*(b-1)*q**2-1)); print('OK K',a,b,flush=True)
assert same(detpoly(nx.cartesian_product(nx.path_graph(3),nx.cycle_graph(4))),detpoly(nx.path_graph(3))**4*detpoly(nx.cycle_graph(4))**3); print('OK P3xC4',flush=True)
H=nx.Graph()
for i,(u,v) in enumerate(nx.complete_graph(4).edges()): H.add_edge(u,('w',i)); H.add_edge(('w',i),v)
assert len(H)==10 and same(detpoly(H),(1-q)**14*(1+q)**14*(3*q**4+2*q**2+1)); print('OK subdivided K4',flush=True)
