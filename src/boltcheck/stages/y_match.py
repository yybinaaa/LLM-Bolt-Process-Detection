"""Exact least-squares grid fitting and square minimum-cost assignment."""
from decimal import Decimal

SCALE = 134400  # 1344 times integer hundredths


def cents(v):
    q = Decimal(str(v))*100
    if not q.is_finite() or int(q)!=q:
        raise ValueError("Expected coordinates rounded to hundredths")
    return int(q)


def axis(values):
    """Fit the eight successive octile means against 0..7 with an intercept."""
    values = sorted(values)
    if len(values)!=64:
        raise ValueError("Need 64 observations")
    # Mean index 3.5, sum of squared index deviations 42. In hundredths
    # the fitted step is s/(2*8*42); the fitted value at 3.5 is sum/64.
    s = sum((2*j-7)*sum(values[8*j:8*j+8]) for j in range(8))
    if s<=0:
        raise ValueError("Nonpositive spacing")
    return [21*sum(values)+(2*j-7)*s for j in range(8)]


def assignment(cost):
    """Shortest augmenting paths; stable row/column order for equal reduced costs."""
    n = len(cost)
    if not n or any(len(row)!=n for row in cost):
        raise ValueError("Expected square cost matrix")
    u,v,p,prev = [[0]*(n+1) for _ in range(4)]
    for i in range(1,n+1):
        p[0]=i
        col=0
        best=[float("inf")]*(n+1)
        visited=[False]*(n+1)
        while p[col]:
            visited[col]=True
            row=p[col]
            delta=float("inf")
            for j in range(1,n+1):
                if visited[j]:
                    continue
                d=cost[row-1][j-1]-u[row]-v[j]
                if d<best[j]:
                    best[j],prev[j]=d,col
                if best[j]<delta:
                    delta,next_col=best[j],j
            for j in range(n+1):
                if visited[j]:
                    u[p[j]]+=delta
                    v[j]-=delta
                else:
                    best[j]-=delta
            col=next_col
        while col:
            p[col]=p[prev[col]]
            col=prev[col]
    by_row=[0]*n
    for j in range(1,n+1):
        by_row[p[j]-1]=j-1
    total=sum(cost[i][j] for i,j in enumerate(by_row))
    if sorted(by_row)!=list(range(n)) or total!=sum(u[1:])+sum(v[1:]):
        raise ValueError("Assignment certificate mismatch")
    # An alternating cycle on tight edges gives another optimum.
    edges=[set() for _ in range(n)]
    for i,values in enumerate(cost):
        for j,c in enumerate(values):
            slack=c-u[i+1]-v[j+1]
            if slack<0:
                raise ValueError("Dual infeasible")
            if slack==0 and j!=by_row[i]:
                edges[i].add(p[j+1]-1)
    for k in range(n):
        for i in range(n):
            if k in edges[i]:
                edges[i].update(edges[k])
    return by_row,total,[i for i in range(n) if i in edges[i]]


def fit(coords):
    # Sorting erases event order for matching. Index is used only to scatter
    # the result back. Identical observations are flagged by the cycle check.
    points=[(cents(x),cents(y)) for x,y in coords]
    order=sorted(range(len(points)),key=points.__getitem__)
    xs,ys=(axis(t) for t in zip(*points))
    nodes=[(x,y) for y in ys for x in xs]
    cost=[[(1344*points[k][0]-x)**2+(1344*points[k][1]-y)**2 for x,y in nodes] for k in order]
    perm,total,cycles=assignment(cost)
    cells=[None]*len(points)
    for idx,n in zip(order,perm):
        cells[idx]=(1+n//8,1+n%8)
    meta=dict(x0=xs[0]/SCALE,y0=ys[0]/SCALE,dx=(xs[1]-xs[0])/SCALE,dy=(ys[1]-ys[0])/SCALE,
              cost=total/(SCALE*SCALE),ambiguous_steps=sorted(order[i]+1 for i in cycles))
    return cells,meta
