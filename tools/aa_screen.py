"""Screen a single record. No physical hole IDs, labels, cohort or pair data."""
from fractions import Fraction
from math import inf
from boltcheck.stages.y_match import axis
from boltcheck.rectgrid import first_inversion


def answer(pred,cells):
    status,i,j=pred
    if status!="ok":
        return ("invalid",None,None,None,None)
    if i is None:
        return ("clear",None,None,None,None)
    return ("flag",i,*cells[i-1],j)


def program(cells,table):
    seq=[table[r-1][c-1] for r,c in cells]
    return locate(seq,cells)


def locate(seq,cells):
    p=first_inversion(seq)
    if p is None:
        return ("clear",None,None,None,None)
    i,j=p
    return ("flag",i+1,*cells[i],j+1)


def grid(points):
    return tuple(axis(a) for a in zip(*points))


def candidates(points,cells,axes,table):
    """Event-order points in cents. All costs in squared 1/1344 cents."""
    if not cells:
        return [None,None]
    xs,ys=axes
    nodes=[(xs[c-1],ys[r-1]) for r,c in cells]
    xy=[(1344*a,1344*b) for a,b in points]
    def cost(i,j):
        return (xy[i][0]-nodes[j][0])**2+(xy[i][1]-nodes[j][1])**2
    denominator=(xs[1]-xs[0])**2+(ys[1]-ys[0])**2
    orig=[cost(i,i) for i in range(64)]
    rc=list(cells)
    seq=[table[r-1][c-1] for r,c in cells]
    before=locate(seq,rc)
    best=[None,None]
    count=0
    for a in range(63):
        for b in range(a+1,64):
            count+=1
            delta=cost(a,b)+cost(b,a)-orig[a]-orig[b]
            if delta<0:
                raise ValueError("nonoptimal assignment")
            seq[a],seq[b]=seq[b],seq[a]
            rc[a],rc[b]=rc[b],rc[a]
            after=locate(seq,rc)
            seq[a],seq[b]=seq[b],seq[a]
            rc[a],rc[b]=rc[b],rc[a]
            for m in (0,1):
                if m and before==after:
                    continue
                if best[m] is None or delta<best[m]["delta"]:
                    best[m]=dict(a=a+1,b=b+1,original=(cells[a],cells[b]),swapped=(cells[b],cells[a]),
                                 delta=delta,denominator=denominator,numerator=2*delta,
                                 before=before,after=after,ties=1)
                elif delta==best[m]["delta"]:
                    best[m]["ties"]+=1
    if count!=2016 or rc!=list(cells):
        raise ValueError("swap enumeration")
    return best


def priority(windows,options):
    if any(a[0]=="invalid" for a in windows):
        return [-inf]*3
    return [-len(set(windows))]+[Fraction(d["numerator"],d["denominator"]) if d else inf for d in options]


def order(scores,permutation):
    if sorted(permutation)!=list(range(len(scores))):
        raise ValueError("tie permutation")
    return sorted(permutation,key=scores.__getitem__)


def validate(points,cells,table,options):
    # Independent dense recomputation of each full cost and program answer.
    xs,ys=grid(points)
    def total(rc):
        return sum((1344*a-xs[c-1])**2+(1344*b-ys[r-1])**2
                   for (a,b),(r,c) in zip(points,rc))
    orig=total(cells)
    base=program(cells,table)
    best=[[],[]]
    for i in range(63):
        for j in range(i+1,64):
            other=list(cells)
            other[i],other[j]=other[j],other[i]
            inc=total(other)-orig
            pred=program(other,table)
            best[0].append((inc,i+1,j+1,pred))
            if pred!=base:
                best[1].append((inc,i+1,j+1,pred))
    for entries,d in zip(best,options):
        if not entries:
            assert d is None
            continue
        inc,a,b,pred=min(entries)
        assert (inc,a,b,pred,base)==(d["delta"],d["a"],d["b"],d["after"],d["before"])
        assert sum(cost==inc for cost,*_ in entries)==d["ties"]


def tests():
    rc=[(r,c) for r in range(1,9) for c in range(1,9)]
    xy=[(100*c,100*r) for r,c in rc]
    table=[[2]*8]+[[1]*8 for _ in range(7)]
    opts=candidates(xy,rc,grid(xy),table)
    validate(xy,rc,table,opts)
    assert opts[0]["ties"]==112 and (opts[0]["a"],opts[0]["b"])==(1,2)
    assert opts[1]["before"]==("flag",1,1,1,9) and opts[1]["after"]==("flag",1,1,2,9)
    assert opts[1]["numerator"]==2*opts[1]["denominator"]
    assert candidates(xy,rc,grid(xy),[[1]*8]*8)[1] is None
    assert priority([("invalid",)],opts)==[-inf]*3
    assert order([1,1,-inf],[1,2,0])==[2,1,0]
    assert priority([("clear",)]*3,[None,None])==[-1,inf,inf]

def screen(points,cells,axes,table,windows):
    opts=candidates(points,cells,axes,table)
    return opts,priority(windows,opts)
