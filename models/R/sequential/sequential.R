# CaRT numerical paper: model implementation.
# INPUT ARGUMENTS:
# f : Daily forcing [precipitation, temperature, PET, training].
# z, a : Five elevation-band heights (m) and area fractions.
# p : Ten CaRT or 37 decoded CaRT+ model coordinates.
# OUTPUT ARGUMENTS:
# q : Simulated discharge (mm per reporting interval).
# J : Analytical discharge Jacobian in the input coordinates.
# Spin-up anchors are held fixed in derivative replays.

# Independent base R daily sequential kernels. No calls to the compiled
# model.
# Construct a forward-mode dual scalar.
# INPUT: v: primal scalar; g: derivative vector.
# OUTPUT: Dual object with value and derivatives.
dual <- function(v,g) structure(list(v=v,g=g),class="cart_dual")
# Extract the primal value.
# INPUT: x: dual or numeric scalar.
# OUTPUT: Numeric primal value.
pr <- function(x) if(inherits(x,"cart_dual")) x$v else x
# Overload arithmetic and comparisons for dual scalars.
# INPUT: e1,e2: dual or numeric operands.
# OUTPUT: Dual arithmetic result or logical comparison.
Ops.cart_dual <- function(e1,e2) {
  if(missing(e2)) {
    if(.Generic=="-") return(dual(-e1$v,-e1$g));
    return(e1)
  }
  a<-pr(e1);
  b<-pr(e2);
  x<-if(inherits(e1,"cart_dual")) e1$g else 0;
  y<-if(inherits(e2,"cart_dual")) e2$g else 0
  switch(.Generic,
  "+"=dual(a+b,x+y), "-"=dual(a-b,x-y),
  "*"=dual(a*b,x*b+a*y), "/"=dual(a/b,(x-(a/b)*y)/b),
  "^"=dual(a^b,if(inherits(e2,"cart_dual")) a^b*(y*log(a)+b*x/a) else b*
  a^(b-1)*x),
  "<"=a<b,">"=a>b,"<="=a<=b,">="=a>=b,"=="=a==b,"!="=a!=b,
  stop(.Generic))
}
# Apply a scalar mathematical function.
# INPUT: x: dual operand; ...: additional generic arguments.
# OUTPUT: Function value and chain-rule derivatives.
Math.cart_dual <- function(x,...) {
  v<-x$v;
  g<-x$g
  switch(.Generic,exp=dual(exp(v),exp(v)*g),expm1=dual(expm1(v),exp(v)*g),
  log=dual(log(v),g/v),log1p=dual(log1p(v),g/(1+v)),
  tanh=dual(tanh(v),(1-tanh(v)^2)*g),
  sqrt=dual(sqrt(v),g/(2*sqrt(v))),abs=dual(abs(v),sign(v)*g),stop(
  .Generic))
}
# Select the larger primal operand.
# INPUT: a,b or x,y: scalar or augmented operands.
# OUTPUT: Selected value and its derivatives.
mx<-function(a,b) if(a<b)b else a
# Select the smaller primal operand.
# INPUT: a,b or x,y: scalar or augmented operands.
# OUTPUT: Selected value and its derivatives.
mn<-function(a,b) if(b<a)b else a
# Restrict a scalar to [0,1].
# INPUT: x: dual or numeric scalar.
# OUTPUT: Clipped scalar and active derivatives.
bound<-function(x) mn(mx(x,0),1)
# Evaluate the logistic response.
# INPUT: x: scalar or augmented operand.
# OUTPUT: Logistic value and derivatives.
sig<-function(x) if(x>=0)1/(1+exp(-x)) else {
  e<-exp(x);
  e/(1+e)
}
# Evaluate nonlinear storage release.
# INPUT: s: water depth; c: recession coefficient.
# OUTPUT: Released depth with derivatives.
rel<-function(s,c) -s*expm1(-.25*log1p(c*s^4))
# Compute elevation-weighted liquid input from snow and rain.
# INPUT: f,z,a: forcing and bands; tt: snow threshold; cf: melt factor; sf:
#   snowfall correction; lapse: temperature lapse rate; rp: PET melt
#   multiplier.
# OUTPUT: Daily liquid input series.
snow<-function(f,z,a,tt,cf,sf,lapse,rp=0) {
  n<-nrow(f);
  s<-as.list(rep(0,5));
  out<-as.list(rep(0,n));
  mean<-sum(z*a)
  for(i in seq_len(n)) for(k in 1:5) {
    warm<-f[i,2]-lapse*((z[k]-mean)/1000)-tt;
    cold<-warm<0
    if(cold)s[[k]]<-s[[k]]+sf*f[i,1]
    melt<-if(cold)0 else cf*warm+rp*f[i,3]
    flux<-melt*(if(melt>s[[k]])s[[k]]/melt else 1)
    s[[k]]<-mx(s[[k]]-flux,0);
    out[[i]]<-out[[i]]+a[k]*(flux+if(cold)0 else f[i,1])
  };
  out
}
# Evaluate the unit hydrograph routing map.
# INPUT: Sequential: v (inflows), b (time base), sym (symmetry). Coupled: z
#   (cascade stores), left,right (inlets), h (duration), g (geometry).
# OUTPUT: Routed output, or analytical stage update and collector flow.
route<-function(v,b,sym) {
  # Evaluate the integrated unit hydrograph.
  # INPUT: t: elapsed time in days.
  # OUTPUT: Integrated response for the enclosing routing time base.
  F<-function(t) {
    if(t<=0)return(0);
    u<-t/b
    if(!sym)return(if(u>1)t-b*(1-1/3.5) else b*u^3.5/3.5)
    if(u<=1)return(b*u^3.5/7);
    if(u<2)t-b+b*(2-u)^3.5/7 else t-b
  }
  n<-length(v)
  # The second branch above is simply base times one.
  m<-ceiling(pr(b)*(if(sym)2 else 1))+1
  w<-lapply(0:(m-1),function(i)F(i+1)-2*F(i)+F(i-1));
  out<-as.list(rep(0,n))
  for(i in seq_len(n)) for(k in seq_len(min(i,m)))out[[i]]<-out[[i]]+w[[
  k]]*v[[i-k+1]]
  out
}
# Advance the groundwater recession map.
# INPUT: s: initial storage; g: recharge; r: recession coefficient.
# OUTPUT: Updated storage and groundwater discharge.
groundwater<-function(s,g,r) {
  g<-mx(g,0);
  y<-g*r
  comp<-if(y<.04)y*(1/3-y*(2/15-y*(17/315-y*62/2835))) else 1-tanh(sqrt(
  y))/sqrt(y)
  ratio<-1-comp;
  den<-1+r*s*ratio
  list((s+g*ratio)/den,(r*s*s*ratio+y*s*ratio+g*comp)/den)
}
# Advance the ten-parameter sequential CaRT.
# INPUT: f,z,a: forcing and bands; p: model parameters; fixed: optional
#   spin-up anchors.
# OUTPUT: Daily discharge and initialization anchors.
cart10<-function(f,z,a,p,fixed=NULL) {
  n<-nrow(f);
  c<-exp(p[[1]]);
  x4<-p[[2]];
  x3<-exp(p[[3]]);
  tau<-exp(p[[4]]);
  x2<-p[[5]]
  liquid<-snow(f,z,a,p[[7]],exp(p[[8]]),p[[9]],exp(p[[10]]))
  half<-.5*(4/9)^4*exp(p[[6]])/c^4
  # Advance the production store during the split step.
  # INPUT: s: initial depth; steps: interval count; spin: spin-up flag.
  # OUTPUT: Production storage and interval flux series.
  prodstore<-function(s,steps,spin) {
    d<-g<-vector("list",steps)
    for(i in seq_len(steps)) {
      if(spin)s<-s-rel(s,half)
      pn<-mx(liquid[[i]]-f[i,3],0);
      en<-mx(f[i,3]-liquid[[i]],0)
      v<-s/c;
      tp<-tanh(pn/c);
      te<-tanh(en/c);
      add<-c*(1-v*v)*tp/(1+v*tp);
      ev<-s*(2-v)*te/(1+(1-v)*te)
      s<-s-ev+add;
      g[[i]]<-rel(s,if(spin)half else 2*half);
      s<-s-g[[i]];
      d[[i]]<-pn-add
    };
    list(s,d,g)
  }
  s0<-if(is.null(fixed))prodstore(.7*c,min(n,1460),TRUE)[[1]] else fixed[[
  1]]
  rs<-prodstore(s0,n,FALSE);
  g<-rs[[3]];
  main<-route(rs[[2]],x4,FALSE);
  bypass<-route(rs[[2]],x4,TRUE);
  h<-.5/x3^4
  # Advance a sequence of routing or recession updates.
  # INPUT: Initial store and enclosing model interval inputs and flags.
  # OUTPUT: Updated store and routed flow series.
  chain<-function(s,u,v,e,h,ns) {
    q<-d<-0
    for(k in seq_len(ns)) {
      before<-rel(s,h);
      s<-s-before;
      x<-e*(s/x3)^3.5;
      m<-mx(s+.5*(u+.9*x),0);
      x<-e*(m/x3)^3.5
      s<-mx(s+u+.9*x,0);
      after<-rel(s,h);
      s<-s-after;
      direct<-mx(v+(1-.9)*x,0);
      d<-d+direct;
      q<-q+before+after+direct
    };
    list(s,q,d)
  }
  # Advance the quick store for one interval.
  # INPUT: s: initial quick storage; i: interval index.
  # OUTPUT: Updated quick storage and discharge.
  quick<-function(s,i) {
    u<-.9*main[[i]];
    v<-(1-.9)*bypass[[i]]
    fi<-chain(s,u/4,v/4,x2/4,h/4,4);
    co<-chain(s,u/2,v/2,x2/2,h/2,2)
    res<-Map(function(x,y)(4*x-y)/3,fi,co);
    nexts<-res[[1]];
    q<-res[[2]];
    d<-res[[3]]
    if(x2<=0 && (nexts<0 || d<0 || q<d || d>v || nexts+q-d>s+u))res<-fi
    list(mx(res[[1]],0),res[[2]])
  }
  if(is.null(fixed)){
    r<-.5*x3;
    for(i in seq_len(min(n,730)))r<-quick(r,i)[[1]];
    r0<-r
  }else r0<-fixed[[2]]
  train<-f[,4]!=0;
  gb<-mx(Reduce("+",g[train])/sum(train),1e-6);
  rate<-1/(gb*tau*tau)
  w0<-if(is.null(fixed))gb*tau else fixed[[3]];
  w<-w0;
  r<-r0;
  out<-vector("list",n)
  for(i in seq_len(n)){
    v<-quick(r,i);
    r<-v[[1]];
    base<-groundwater(w,g[[i]],rate);
    w<-base[[1]];
    out[[i]]<-v[[2]]+base[[2]]
  }
  list(out,list(s0,r0,w0))
}
# Advance the surface store.
# INPUT: s: initial storage; rain,demand: forcing depths; cap: capacity; b:
#   drainage rate.
# OUTPUT: Updated surface storage, runoff and evaporation.
surface<-function(s,rain,demand,cap,b) {
  net<-rain-demand;
  eb<--expm1(-b);
  free<-s*(1-eb)+net*eb/b
  over<-net>=0 && free>cap;
  spill<-mx(net-b*cap,1e-12);
  tc<-mn(log1p(b*mx(cap-s,0)/spill)/b,1)
  t0<-log1p(b*s/mx(-net,1e-12))/b;
  empty<-net<0 && t0<1;
  t<-if(over)tc else if(empty)t0 else 1;
  x<-b*t
  psi<-if(x<.05)x*(.5-x*(1/6-x*(1/24-x/120))) else 1+expm1(-x)/x
  drainage<--s*expm1(-x)+net*t*psi+if(over)b*cap*(1-tc) else 0
  overflow<-if(over)spill*(1-tc) else 0;
  ev<-if(empty)demand*t0+rain*(1-t0) else demand
  list(if(over)cap else if(empty)0 else free,overflow+drainage,mx(demand-
  ev,0))
}
# Evaluate the Pareto production-store water balance.
# INPUT: Store, rain, demand, capacity, percolation, shape and net flag.
# OUTPUT: Updated storage/interval fluxes or RHS flux rates.
pareto<-function(s,rain,demand,cap,perc,shape,net) {
  input<-if(net)mx(rain-demand,0) else rain;
  pot<-if(net)mx(demand-rain,0) else demand;
  inter<-if(net)mn(rain,demand) else 0
  def<-mx(1-bound(s/cap),1e-7);
  ex<-shape+1;
  ratio<-input/(ex*cap*exp(log(def)/ex))
  retained<-mn(if(ratio>=1)cap*def else -cap*def*expm1(ex*log1p(-ratio)),
  input)
  d2<-def*def;
  resp<-tanh(pot/cap);
  ev<-mn(cap*(1-d2)*resp/(1+d2/def*resp),s)
  s<-s+retained-ev;
  g<-rel(s,perc/cap^4);
  list(s-g,input-retained,g,ev+inter)
}
# Evaluate the stable exponential decay response.
# INPUT: r: dimensionless rate-times-duration.
# OUTPUT: Fraction released.
decay<-function(r) if(r<1e-3)r*(1-r/2+r*r/6) else -expm1(-r)
# Evaluate the near-stream or wetness store water balance.
# INPUT: Storage, rain, demand, capacity and residence time.
# OUTPUT: Updated storage/interval fluxes or RHS flux rates.
zone<-function(s,rain,demand,c,t) {
  v<-s/c;
  rec<-1/t;
  inp<-mx(rain-demand,0)
  if(demand>rain) {
    d<-(demand-rain)/c;
    rate<-2*d+rec;
    de<-decay(rate);
    x<-v*(d/rate)*de
    nxt<-v*(1-de)/(1-x);
    fac<-if(abs(pr(x))<1e-3)1+x/2+x*x/3 else -log1p(-x)/x
    integ<-v*(de/rate)*fac;
    run<-0
  }else{
    wet<-inp/c;
    rate<-sqrt(rec*rec+4*wet*wet);
    eq<-2*wet/(rec+rate);
    den<-2*wet*v+rec+rate;
    ratio<-2*wet*(v-eq)/den;
    de<-decay(rate)
    nxt<-eq+(v-eq)*(1-ratio)*(1-de)/(1-ratio*(1-de));
    y<-ratio*de/(1-ratio)
    fac<-if(abs(pr(y))<1e-3)1-y/2+y*y/3 else log1p(y)/y
    integ<-eq+2*(v-eq)*de/(den*(1-ratio))*fac;
    run<-inp-c*(nxt-v)-c*rec*integ
  };
  q<-c*rec*integ;
  list(c*nxt,run,q,rain-run-q-(c*nxt-s))
}
# Apply the channel outflow loss map.
# INPUT: q: incoming discharge; c: channel smoothing scale.
# OUTPUT: Reported discharge.
channel<-function(q,c){
  if(q<0)return(q);
  x<-q/c;
  if(x<.001).5*q*x else q+c*expm1(-x)
}
# Compute the ground-temperature response.
# INPUT: f: daily forcing; tg: thermal response time.
# OUTPUT: Daily ground-temperature series.
soilheat<-function(f,tg) {
  n<-nrow(f);
  m<-mean(f[f[,4]!=0,2]);
  ground<-rep(m,n);
  d<-numeric(n);
  old<-oldd<-0;
  t<-pr(tg)
  for(k in seq_len(min(n,365))){
    v<-2*pnorm(-sqrt(2*t/k));
    dv<--exp(-t/k)/sqrt(pi*t*k);
    an<-f[seq_len(n-k+1),2]-m
    ground[k:n]<-ground[k:n]+(v-old)*an;
    d[k:n]<-d[k:n]+(dv-oldd)*an;
    old<-v;
    oldd<-dv
  };
  if(inherits(tg,"cart_dual"))Map(function(v,d)dual(v,d*tg$g),ground,
  d) else as.list(ground)
}
# Advance the 37-coordinate sequential CaRT+.
# INPUT: f,z,a: forcing and bands; p: model parameters; fixed: optional
#   spin-up anchors.
# OUTPUT: Daily discharge and initialization anchors.
cart27<-function(f,z,a,p,fixed=NULL) {
  names(p)<-strsplit(
  paste0("c x4 x3 tau x2 kp tt cf sfcf w cz tz kv le b cu tu ",
  "loss cd gamma j rp pstar af ct tth lams lapse amin thc ",
  "sth tf sf tg tv sv tauv")," ")[[1]]
  with(p,{
    n<-nrow(f);
    spin<-min(n,1460);
    kp<-(4/9)^4*kp;
    veg<-lapply(f[,2],function(t)sig((t-tv)/sv));
    ye<-min(n,365)
    start<-Reduce("+",lapply(veg[seq_len(ye)],function(x)x/ye));
    mem<-0;
    de<-exp(-1/tauv);
    gain<-1-de;
    tail<-gain*exp(-2048/tauv)
    demand<-vector("list",n)
    for(i in seq_len(n)){
      mem<-de*mem+gain*(veg[[i]]-start);
      if(i>2048)mem<-mem-tail*(veg[[i-2048]]-start);
      demand[[i]]<-f[i,3]*(1-kv*(1-bound(start+mem)))
    }
    liquid<-snow(f,z,a,tt,cf,sfcf,lapse,rp);
    heat<-soilheat(f,tg)
    # Advance the upstream stores for one interval.
    # INPUT: st: upstream store values; i: interval index.
    # OUTPUT: Updated upstream stores and associated fluxes.
    upstream<-function(st,i){
      u<-st[[1]];
      s<-st[[2]];
      zz<-st[[3]];
      wet<-st[[4]]
      top<-surface(u,liquid[[i]],demand[[i]],cu,1/tu);
      u<-top[[1]];
      rain<-top[[2]];
      e<-top[[3]]
      excess<-channel(mx(rain-e,0),pstar);
      sb<-s;
      wb<-wet
      root<-pareto(s,rain-excess,e,c,kp,b,TRUE);
      s<-root[[1]]
      near<-zone(zz,rain-excess,e,cz,tz);
      zz<-near[[1]];
      wet<-zone(wet,rain-excess,e,ct,tth)[[1]]
      active<-amin+(1-amin)*sig((.5*(wb+wet)/ct-thc+lams*bound(.5*(sb+s)/
      c))/sth)
      list(u,s,zz,wet,(1-w)*root[[2]]+w*near[[2]]+excess,(1-w)*root[[3]],
      mx(e-((1-w)*root[[4]]+w*near[[4]]),0),w*near[[3]],active)
    }
    if(is.null(fixed)){
      st<-list(.5*cu,.7*c,.3*cz,.3*ct);
      for(i in seq_len(spin))st<-upstream(st,i)[1:4];
      st[[2]]<-mn(st[[2]],c);
      anchors<-st
    }else anchors<-fixed[1:4]
    st<-anchors;
    run<-g<-rem<-slow<-active<-vector("list",n)
    for(i in seq_len(n)){
      v<-upstream(st,i);
      st<-v[1:4];
      run[[i]]<-v[[5]];
      g[[i]]<-v[[6]];
      rem[[i]]<-v[[7]];
      slow[[i]]<-v[[8]];
      active[[i]]<-v[[9]]
    }
    # Advance depression storage.
    # INPUT: d: initial depression storage; i: interval index.
    # OUTPUT: Updated depression storage and fluxes.
    dep<-function(d,i)pareto(d,run[[i]],rem[[i]],cd,0,1,FALSE)
    if(is.null(fixed)){
      d<-.5*cd;
      for(i in seq_len(spin))d<-dep(d,i)[[1]];
      d0<-d
    }else d0<-fixed[[5]]
    d<-d0
    for(i in seq_len(n)){
      v<-dep(d,i);
      d<-v[[1]];
      run[[i]]<-v[[2]];
      g[[i]]<-g[[i]]+v[[3]];
      rem[[i]]<-mx(rem[[i]]-v[[4]],0)
    }
    train<-f[,4]!=0;
    gb<-mx(Reduce("+",g[train])/sum(train),1e-6);
    rate<-1/(gb*tau*tau);
    gw0<-if(is.null(fixed))gb*tau else fixed[[6]];
    gw<-gw0
    for(i in seq_len(n)){
      # Evaluate soil water uptake.
      # INPUT: s: soil depth; remaining demand from enclosing interval.
      # OUTPUT: Uptake depth and derivatives.
      uptake<-function(s)-s*expm1(-.5*le*rem[[i]]/(s*exp(-.25*le*rem[[i]]/
      (s+gw0))+gw0))
      gw<-gw-uptake(gw);
      v<-groundwater(gw,g[[i]],rate);
      gw<-v[[1]];
      gw<-gw-uptake(gw);
      slow[[i]]<-slow[[i]]+v[[2]]
    }
    bypass<-Map(function(r,v)r*gamma*v,run,active);
    routed<-route(Map("-",run,bypass),x4,FALSE);
    direct<-route(bypass,x4,TRUE)
    mult<-lapply(seq_len(n),function(i)log(active[[i]])-log(10)*247.8*(1/(
    mx(heat[[i]],0)+133.15)-1/153.15)-af*sig((tf-f[i,2])/sf))
    release<-.25/x3^4;
    exchange<-x2*(30/x3)^3.5
    # Advance the quick store for one interval.
    # INPUT: s: initial quick storage; i: interval index.
    # OUTPUT: Updated quick storage and discharge.
    quick<-function(s,i) {
      u<-routed[[i]]+.9*j;
      v<-direct[[i]]+.1*j
      # Advance a sequence of routing or recession updates.
      # INPUT: Initial store and enclosing model interval inputs and flags.
      # OUTPUT: Updated store and routed flow series.
      chain<-function(s,ns){
        q<-0;
        a<-u/ns;
        b<-v/ns;
        e<-exchange/ns;
        h<-.5*release/ns
        # Evaluate nonlinear quick-store release.
        # INPUT: s: quick storage depth; rate from enclosing interval.
        # OUTPUT: Released depth.
        lrel<-function(s)-s*expm1(-log1p(4*h*exp(6*tanh(mult[[i]]/6))*s^
        4)/4)
        for(k in seq_len(ns)){
          q1<-lrel(s);
          s<-s-q1;
          e1<-e*(mx(s,0)/30)^3.5;
          ex<-e*(mx(s+.5*(a+.9*e1),0)/30)^3.5
          nxt<-mx(s+a+.9*ex,0);
          d<-mx(b+.1*ex,0);
          q2<-lrel(nxt);
          s<-nxt-q2;
          q<-q+q1+q2+d
        };
        list(s,q)
      }
      fi<-chain(s,4);
      co<-chain(s,2);
      res<-Map(function(x,y)(4*x-y)/3,fi,co);
      list(res[[1]]+mx(-res[[1]],0),res[[2]])
    }
    if(is.null(fixed)){
      r<-.5*x3;
      for(i in seq_len(min(n,730)))r<-quick(r,i)[[1]];
      r0<-r
    }else r0<-fixed[[7]]
    r<-r0;
    out<-vector("list",n)
    for(i in seq_len(n)){
      v<-quick(r,i);
      r<-v[[1]];
      out[[i]]<-channel(v[[2]]+slow[[i]],loss)
    }
    list(out,c(anchors,list(d0,gw0,r0)))
  })
}
# Evaluate daily sequential CaRT or CaRT+.
# INPUT: f,z,a: forcing and bands; p: model parameters; joint: tangent flag;
#   seed: coordinate scales.
# OUTPUT: Daily discharge and parameter Jacobian.
simulate_sequential<-function(f,z,a,p,joint,seed){
  solve<-if(length(p)==10)cart10 else cart27
  out<-solve(f,z,a,as.list(p));
  q<-vapply(out[[1]],pr,0.)
  if(!joint)return(list(q=q,j=matrix(numeric(),length(q),0)))
  par<-lapply(seq_along(p),function(i){
    g<-numeric(length(p));
    g[i]<-1;
    dual(
    p[i],g)
  })
  replay<-solve(f,z,a,par,lapply(out[[2]],pr));
  jac<-t(vapply(replay[[1]],function(x)if(inherits(x,
  "cart_dual"))x$g else numeric(length(p)),numeric(length(p))))
  list(q=q,j=sweep(jac,2,seed,"*"))
}

