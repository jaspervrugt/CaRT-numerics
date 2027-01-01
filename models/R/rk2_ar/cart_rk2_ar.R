# Independent vectorized base-R daily CaRT / CaRT+ RK2-AR.
# Numeric matrices contain the primal column and 10 or 42 native tangents.
# The routing cascades are integrated analytically. No native binding.
#
# INPUT ARGUMENTS:
# f: daily precipitation, temperature, PET and training mask.
# z,a: elevation-band heights and area weights.
# p: native model parameters; joint selects the analytical Jacobian.
# rtol,atol: adaptive error tolerances; chain: optional coordinate map.
# OUTPUT ARGUMENTS:
# q: interval discharge; j: analytical discharge Jacobian.
cart_matrix_sim <- function(f,z,a,p,joint=FALSE,rtol=.001,atol=.001,chain=
NULL) {
  plus <- length(p)==42L;
  stopifnot(plus || length(p)==10L,ncol(f)==4L)
  L <- 1L+length(p)*joint;
  m <- 16L;
  n <- nrow(f);
  ns <- if(plus) 14+3*m else 8+3*m
  # Construct constant augmented rows.
  # INPUT: v: numeric primal values.
  # OUTPUT: Matrix with primal values and zero derivative lanes.
  cons <- function(v) {
    v <- as.numeric(v);
    cbind(v,matrix(0,length(v),L-1L))
  }
  # Select rows without dropping matrix dimensions.
  # INPUT: x: augmented matrix; i: row indices.
  # OUTPUT: Selected augmented rows.
  row <- function(x,i) x[i,,drop=FALSE]
  # Broadcast a single augmented row.
  # INPUT: x: augmented matrix; nr: target row count.
  # OUTPUT: Matrix with nr rows.
  expand <- function(x,nr) if(nrow(x)==nr) x else x[rep(1L,nr),,drop=FALSE]
  # Broadcast two operands to a common row count.
  # INPUT: x,y: augmented operand matrices.
  # OUTPUT: List of the two conformable matrices.
  pair <- function(x,y) {
    nr <- max(nrow(x),nrow(y));
    list(expand(x,nr),expand(y,nr))
  }
  # Apply the product rule.
  # INPUT: x,y: augmented operand matrices.
  # OUTPUT: Product and its analytical derivatives.
  mul <- function(x,y) {
    xy <- pair(x,y);
    x<-xy[[1]];
    y<-xy[[2]];
    cbind(x[,1]*y[,1],x[,-1,drop=FALSE]*y[,1]+y[,-1,drop=FALSE]*x[,1])
  }
  # Apply the quotient rule.
  # INPUT: x,y: augmented numerator and denominator.
  # OUTPUT: Quotient and its analytical derivatives.
  div <- function(x,y) {
    xy <- pair(x,y);
    x<-xy[[1]];
    y<-xy[[2]];
    v<-x[,1]/y[,1];
    cbind(v,(x[,-1,drop=FALSE]-y[,-1,drop=FALSE]*v)/y[,1])
  }
  # Add augmented operands.
  # INPUT: x,y: augmented operand matrices.
  # OUTPUT: Sum and its analytical derivatives.
  add <- function(x,y) {
    xy<-pair(x,y);
    xy[[1]]+xy[[2]]
  }
  # Subtract augmented operands.
  # INPUT: x,y: augmented operand matrices.
  # OUTPUT: Difference and its analytical derivatives.
  sub <- function(x,y) add(x,-y)
  # Raise an augmented operand to a scalar power.
  # INPUT: x: augmented base; k: scalar exponent.
  # OUTPUT: Power and its analytical derivatives.
  pow <- function(x,k) {
    v<-x[,1]^k;
    cbind(v,x[,-1,drop=FALSE]*(k*x[,1]^(k-1)))
  }
  # Apply a scalar function and its chain rule.
  # INPUT: x: augmented operand; fun,df: function and derivative.
  # OUTPUT: Transformed primal and tangent matrix.
  unary <- function(x,fun,df) cbind(fun(x[,1]),x[,-1,drop=FALSE]*df(x[,1]))
  # Evaluate the exponential.
  # INPUT: x: augmented operand.
  # OUTPUT: Transformed primal and derivatives.
  expD <- function(x) unary(x,exp,exp)
  # Evaluate the exponential minus one.
  # INPUT: x: augmented operand.
  # OUTPUT: Transformed primal and derivatives.
  expm1D <- function(x) unary(x,expm1,exp)
  # Evaluate the natural logarithm.
  # INPUT: x: augmented operand.
  # OUTPUT: Transformed primal and derivatives.
  logD <- function(x) unary(x,log,function(v) 1/v)
  # Evaluate the logarithm of one plus x.
  # INPUT: x: augmented operand.
  # OUTPUT: Transformed primal and derivatives.
  log1pD <- function(x) unary(x,log1p,function(v) 1/(1+v))
  # Evaluate the hyperbolic tangent.
  # INPUT: x: augmented operand.
  # OUTPUT: Transformed primal and derivatives.
  tanhD <- function(x) unary(x,tanh,function(v) 1-tanh(v)^2)
  # Evaluate the logistic response.
  # INPUT: x: scalar or augmented operand.
  # OUTPUT: Logistic value and derivatives.
  sig <- function(x) unary(x,plogis,function(v) plogis(v)*(1-plogis(v)))
  # Choose an active branch using primal comparisons.
  # INPUT: x,y: augmented operands; ismin: select minimum.
  # OUTPUT: Selected rows and corresponding tangents.
  choose <- function(x,y,ismin) {
    xy<-pair(x,y);
    x<-xy[[1]];
    y<-xy[[2]];
    i<-if(ismin) y[,1]<x[,1] else y[,1]>x[,1];
    x[i,]<-y[i,,drop=FALSE];
    x
  }
  # Select the smaller primal operand.
  # INPUT: a,b or x,y: scalar or augmented operands.
  # OUTPUT: Selected value and its derivatives.
  mn <- function(x,y) choose(x,y,TRUE);
  # Select the larger primal operand.
  # INPUT: a,b or x,y: scalar or augmented operands.
  # OUTPUT: Selected value and its derivatives.
  mx <- function(x,y) choose(x,y,FALSE)
  # Restrict wetness to [0,1].
  # INPUT: x: augmented wetness.
  # OUTPUT: Clipped wetness and active derivatives.
  clip <- function(x) mn(mx(x,cons(0)),cons(1))
  P <- cons(p);
  if(joint) P[,-1]<-diag(length(p));
  # Read a native parameter row.
  # INPUT: i: native parameter index.
  # OUTPUT: Primal parameter and its seeded derivatives.
  par <- function(i) row(P,i)
  off <- (z-sum(a*z))/1000;
  train <- f[,4]==1;
  nd<-sum(train);
  stopifnot(nd>0)
  t<-0:m/m;
  h<-diff(t^2.5);
  eta9<-h/rev(cumsum(rev(h)))
  t<-0:(2*m)/m;
  h<-ifelse(t<=1,.5*t^2.5,1-.5*(2-t)^2.5);
  h<-diff(h);
  eta1<-h/rev(cumsum(rev(h)))
  rate<-div(cons(m),par(if(plus) 34 else 2))
  # Evaluate a linear routing cascade.
  # INPUT: y: store rows; inflow: input rate; eta: collector fractions.
  # OUTPUT: State rates and total collector outflow.
  cascade <- function(y,inflow,eta) {
    rel<-mul(y,rate);
    list(dy=rbind(inflow,rel[-nrow(rel),,drop=FALSE]*(1-head(eta,-1)))-rel,
    out=crossprod(eta,rel))
  }
  # Exact constant/linear-inlet cascade coefficients and rate derivatives.
  # The Poisson tails are evaluated using the regularized gamma function.
  # Evaluate analytical linear-inlet routing coefficients.
  # INPUT: h: substep duration (days); m: number of stages.
  # OUTPUT: Routing coefficients and rate derivatives.
  coefficients <- function(h,m) {
    x <- h*rate[1,1]
    j <- seq_len(m)-1L
    pp <- dpois(j,x)
    tail <- pgamma(x,shape=seq_len(m+1L),lower.tail=TRUE)
    aa <- h*tail[seq_len(m)]/x
    bb <- h*(tail[seq_len(m)]-seq_len(m)*tail[seq_len(m)+1L]/x)/x
    da <- h*(h*pp-aa)/x
    db <- h*(aa-2*bb)/x
    dp <- h*(c(0,head(pp,-1))-pp)
    list(p=pp,dp=dp,a=aa,da=da,b=bb,db=db)
  }
  # Precompute the geometry of each triangular transition matrix once.
  # Prepare routing geometry.
  # INPUT: eta: collector fractions.
  # OUTPUT: Routing stage geometry used by the analytical update.
  geometry <- function(eta) {
    m <- length(eta)
    surv <- c(1,cumprod(1-head(eta,-1)))
    lag <- outer(seq_len(m),seq_len(m),'-')
    weights <- outer(surv,surv,'/');
    weights[lag<0] <- 0
    list(surv=surv,weights=weights,index=pmax(lag,0)+1L,m=m)
  }
  g9 <- geometry(eta9);
  g1 <- geometry(eta1)
  # INPUT: augmented storage matrix, inlet rows, step and geometry.
  # OUTPUT: exact Euler/linear-inlet endpoints and mean collector fluxes.
  # Evaluate the unit hydrograph routing map.
  # INPUT: Sequential: v (inflows), b (time base), sym (symmetry). Coupled:
  #   z (cascade stores), left,right (inlets), h (duration), g (geometry).
  # OUTPUT: Routed output, or analytical stage update and collector flow.
  route <- function(z,left,right,h,g) {
    cc <- coefficients(h,g$m)
    M <- g$weights*matrix(cc$p[g$index],g$m,g$m)
    DM <- g$weights*matrix(cc$dp[g$index],g$m,g$m)
    a <- g$surv*cc$a;
    da <- g$surv*cc$da
    b <- g$surv*cc$b;
    db <- g$surv*cc$db
    e <- M%*%z + a%o%as.vector(left)
    l <- left[1,1];
    r <- right[1,1]
    if(joint) e[,-1] <- e[,-1,drop=FALSE] +
    (as.vector(DM%*%z[,1])+da*l)%o%rate[1,-1]
    q <- e + b%o%as.vector(right-left)
    if(joint) q[,-1] <- q[,-1,drop=FALSE] +
    (db*(r-l))%o%rate[1,-1]
    list(e=e,q=q,ue=(h*left+matrix(colSums(z-e),1,L))/h,
    uh=(h/2*(left+right)+matrix(colSums(z-q),1,L))/h)
  }
  # Integrate the same augmented RK2-AR system over one forcing segment.
  # INPUT: y, duration, RHS, previous proposed step, recharge pilot flag.
  # OUTPUT: accepted state matrix and next proposed step.
  # Advance one forcing interval by adaptive RK2-AR.
  # INPUT: y: augmented state; dt,next_h: durations; rhs: rate callback;
  #   pilot: spin-up flag.
  # OUTPUT: Updated augmented state and proposed step size.
  integrate <- function(y,dt,rhs,next_h,pilot) {
    offset <- if(plus) 14L else 8L
    i9 <- (offset+1L):(offset+m);
    i1 <- (offset+m+1L):ns
    zero <- matrix(0,2,L);
    t <- 0
    for(trial in seq_len(100000L)) {
      endpoint <- t+min(next_h,dt-t);
      h <- endpoint-t
      if(pilot) {
        k <- rhs(y,NULL)$out;
        e <- y+h*k
        q <- y+.5*h*k+.5*h*rhs(e,NULL)$out
      } else {
        f0 <- rhs(y,zero);
        left <- f0$inlets
        e <- y+h*f0$out;
        right <- rhs(e,zero)$inlets
        r9 <- route(y[i9,,drop=FALSE],row(left,1),row(right,1),h,g9)
        r1 <- route(y[i1,,drop=FALSE],row(left,2),row(right,2),h,g1)
        k <- rhs(y,rbind(r9$ue,r1$ue))$out;
        e <- y+h*k
        e[i9,] <- r9$e;
        e[i1,] <- r1$e
        c <- rbind(r9$uh,r1$uh);
        k <- rhs(y,c)$out
        saved <- e[offset,]
        if(plus) e[offset,] <- y[offset,]+h*k[offset,]
        l <- rhs(e,c)$out;
        e[offset,] <- saved
        q <- y+.5*h*k+.5*h*l;
        q[i9,] <- r9$q;
        q[i1,] <- r1$q
      }
      err <- sqrt(mean(((q-e)/(atol+rtol*abs(q)))^2))
      next_h <- h*(if(is.finite(err)) min(5,max(.2,.9/sqrt(err))) else .2)
      if(err<=1) {
        y <- q;
        t <- endpoint
        if(dt-t<=10*.Machine$double.eps*dt) return(list(y=y,h=next_h))
      }
    }
    stop('RK2-AR step limit')
  }
  if(!plus) {
    C<-expD(par(1));
    X3<-expD(par(3));
    tau<-expD(par(4));
    kp<-(4/9)^4*expD(par(6));
    cf<-expD(par(8));
    gamma<-expD(par(10));
    gbar<-cons(0)
    # Evaluate the catchment right-hand side.
    # INPUT: State matrix, pilot flag, interval forcing and optional
    #   collectors.
    # OUTPUT: State derivatives and the routing inlet rates.
    rates <- function(y,pilot,snow,net,demand,atm,rain,cold,collectors=
    NULL) {
      dy<-matrix(0,nrow(y),L);
      dy[1:5,]<-snow;
      soil<-row(y,6);
      s<-div(soil,C);
      s2<-mul(s,s)
      inf<-mul(cons(1)-s2,net);
      ev<-mul(mul(s,cons(2)-s),demand);
      recharge<-.25*mul(mul(kp,soil),mul(s2,s2));
      dy[6,]<-inf-ev-recharge
      if(pilot){
        dy[7,]<-recharge;
        return(list(out=dy,inlets=NULL))
      }
      direct<-net-inf;
      inlets<-rbind(.9*direct,.1*direct)
      if(is.null(collectors)) {
        c9<-cascade(row(y,9:(8+m)),row(inlets,1),eta9)
        c1<-cascade(row(y,(9+m):ns),row(inlets,2),eta1)
        dy[9:(8+m),]<-c9$dy;
        dy[(9+m):ns,]<-c1$dy
      } else {
        c9<-list(out=row(collectors,1));
        c1<-list(out=row(collectors,2))
      }
      R<-mx(row(y,7),cons(0));
      W<-mx(row(y,8),cons(0));
      r<-div(R,X3);
      loss<--mul(par(5),pow(r,3.5));
      qr<-.25*mul(R,pow(r,4));
      qb<-mx(c1$out-.1*loss,cons(0));
      qg<-div(mul(W,W),mul(gbar,mul(tau,tau)))
      dy[7,]<-c9$out-qr-.9*loss;
      dy[8,]<-recharge-qg;
      dy[ns+1,]<-qr+qb+qg;
      dy[ns+2,]<-atm+ev;
      dy[ns+3,]<-.9*loss+mn(c1$out,.1*loss);
      dy[ns+4,]<-cons(rain)+(par(9)-cons(1))*rain*sum(a[cold]);
      dy[ns+5,]<-recharge;
      list(out=dy,inlets=inlets)
    }
    # Perform one forcing pass.
    # INPUT: pilot: true for reference recharge initialization.
    # OUTPUT: Reference recharge or augmented daily discharge.
    run <- function(pilot) {
      N<-if(pilot)7 else ns+5;
      lim<-if(pilot)max(which(train)) else n;
      y<-matrix(0,N,L);
      y[6,]<-.7*C;
      if(!pilot){
        y[7,]<-.5*X3;
        y[8,]<-mul(gbar,tau)
      };
      out<-matrix(0,lim,L);
      recharge<-cons(0);
      next_h<-.001
      for(i in seq_len(lim)) {
        rain<-f[i,1];
        pet<-cons(f[i,3]);
        warm<-sub(sub(cons(f[i,2]),off%o%as.vector(gamma)),par(7));
        cold<-warm[,1]<0;
        snowfall<-as.numeric(cold)%o%as.vector(par(9))*rain;
        potential<-mul(mx(warm,cons(0)),cf)
        active<-y[1:5,1]>0|snowfall[,1]-potential[,1]>0;
        now<-0;
        prev<-y
        # Recompute liquid input after a snow depletion event.
        # INPUT: active: logical snow-band activity flags.
        # OUTPUT: Snow rates, net liquid, remaining demand and evaporation.
        forcing<-function(active){
          melt<-potential;
          if(any(!active))melt[!active,]<-mn(row(melt,which(!active)),mx(
          row(snowfall,which(!active)),cons(0)));
          snow<-snowfall-melt;
          liquid<-crossprod(a,cons(as.numeric(!cold)*rain)+melt);
          e0<-mn(liquid,pet);
          list(snow=snow,net=liquid-e0,demand=pet-e0,atm=e0)
        }
        # Evaluate rates for current snow activity.
        # INPUT: x: augmented state; act: active bands; c: optional
        #   collectors.
        # OUTPUT: RHS output and routing inlets.
        calc<-function(x,act,c=NULL){
          w<-forcing(act);
          rates(x,pilot,w$snow,w$net,w$demand,w$atm,rain,cold,c)
        }
        while(now<1){
          w<-forcing(active);
          hits<-rep(Inf,5);
          draining<-active&w$snow[,1]<0;
        hits[draining]<-pmax(0,y[which(draining),1])/(-w$snow[draining,1]);
          dt<-min(1-now,hits);
          if(dt>0){
            step<-integrate(y,dt,function(x,c)calc(x,active,c),
            next_h,pilot);
            y<-step$y;
            next_h<-step$h
          };
          now<-now+dt
          for(hit in which(hits<=dt)){
            if(joint){
              before<-calc(y,active)$out;
              event<--y[hit,-1]/before[hit,1]
            };
            active[hit]<-FALSE;
            y[hit,]<-0;
            if(joint){
              after<-calc(y,active)$out;
              y[,-1]<-y[,-1]+(before[,1]-after[,1])%o%event;
              y[hit,]<-0
            }}
          if(1-now<1e-14)now<-1
        };
        if(pilot){
          if(train[i])recharge<-recharge+row(y,7)-row(prev,
          7)
        }else out[i,]<-y[ns+1,]-prev[ns+1,]
      };
      if(pilot)recharge else out
    };
    gbar<-mx(run(TRUE)/nd,cons(1e-6));
    out<-run(FALSE)
  } else {
    mr<-max(sum(f[train,1])/nd,.1);
    mt<-sum(f[train,2])/nd;
    ground<-rep(mt,n);
    dg<-numeric(n);
    old<-dold<-0;
    tg<-p[13]
    for(lag in seq_len(min(n,365))){
      v<-2*pnorm(-sqrt(2*tg/lag));
      d<--exp(-tg/lag)/sqrt(pi*tg*lag);
      an<-f[seq_len(n-lag+1),2]-mt;
      ground[lag:n]<-ground[lag:n]+(v-old)*an;
      dg[lag:n]<-dg[lag:n]+(d-dold)*an;
      old<-v;
      dold<-d
    }
    G<-cons(ground);
    if(joint)G[,14]<-dg;
    veg<-sig(div(sub(cons(f[,2]),par(23)),par(24)));
    vego<-matrix(colMeans(row(veg,1:min(n,365))),1,L);
    upland<-cons(1)-par(14);
    avail<-.02;
    trans<-.01;
    ref<-cons(0)
    # Evaluate the Pareto production-store water balance.
    # INPUT: Store, rain, demand, capacity, percolation, shape and net flag.
    # OUTPUT: Updated storage/interval fluxes or RHS flux rates.
    pareto<-function(store,rain,pet,cap,shape,perc,net){
      s<-clip(div(store,
      cap));
      def<-cons(1)-s;
      nu<-div(shape,cons(1)+shape);
      inter<-if(net)mn(rain,pet) else cons(0);
      retain<-if(def[1]<trans)mul(def/trans,expD(nu*log(trans)))else expD(
      mul(nu,logD(def)));
      list(q=mul(rain-inter,cons(1)-retain),e=inter+mul(pet-inter,cons(1)-
      pow(def,2)),d=.25*mul(mx(store,cons(0)),log1pD(mul(perc,pow(s,
      4)))))
    }
    # Evaluate the near-stream or wetness store water balance.
    # INPUT: Storage, rain, demand, capacity and residence time.
    # OUTPUT: Updated storage/interval fluxes or RHS flux rates.
    zone<-function(store,rain,pet,cap,days){
      s<-clip(div(store,cap));
      inter<-mn(rain,pet);
      list(q=mul(rain-inter,pow(s,2)),e=inter+mul(pet-inter,mul(s,cons(2)-
      s)),d=div(mx(store,cons(0)),days))
    }
    # Evaluate smooth excess liquid.
    # INPUT: w: liquid input; cap: smoothing scale.
    # OUTPUT: Liquid excess and analytical derivatives.
    excess<-function(w,cap){
      x<-div(w,cap);
      if(x[1]<.001)mul(cap,mul(x,x)/2-pow(x,3)/6+pow(x,4)/24-pow(x,5)/
      120)else w+mul(cap,expm1D(-x))
    }
    # Evaluate the catchment right-hand side.
    # INPUT: State matrix, pilot flag, interval forcing and optional
    #   collectors.
    # OUTPUT: State derivatives and the routing inlet rates.
    rates<-function(x,pilot,pet,snow,melt,liquid_rain,effective,thermal,
    sublimation,vegetation,collectors=NULL){
      water<-mx(row(x,1:5),cons(0))/avail;
      su<-mn(sublimation,water);
      me<-mn(mx(water-su,cons(0)),melt);
      liquid<-liquid_rain+crossprod(a,me)
      demand<-mul(pet,cons(1)-mul(par(22),cons(1)-clip(row(x,12))));
      eh<-mn(demand,mx(row(x,6),cons(0))/avail);
      qh<-div(mx(row(x,6),cons(0)),par(8));
      fh<-qh+mul(mx(liquid-eh-qh,cons(0)),clip((div(row(x,6),par(7))-cons(
      1-trans))/trans));
      ep<-mx(demand-eh,cons(0));
      qx<-excess(mx(fh-ep,cons(0)),par(12));
      ps<-fh-qx
      s<-pareto(row(x,7),ps,ep,par(9),par(11),par(10),TRUE);
      near<-zone(row(x,8),ps,ep,par(15),par(16));
      wet<-zone(row(x,9),ps,ep,par(26),par(27));
      ez<-mul(upland,s$e)+mul(par(14),near$e);
      fast<-qx+mul(upland,s$q)+mul(par(14),near$q);
      aux<-pareto(row(x,10),fast,mx(ep-ez,cons(0)),par(17),par(18),par(
      19),FALSE);
      dr<-mul(upland,s$d)+aux$d
      upstream<-rbind(snow-su-me,liquid-eh-fh,ps-s$q-s$e-s$d,ps-near$q-
      near$e-near$d,ps-wet$q-wet$e-wet$d,fast-aux$q-aux$e-aux$d,cons(
      0),div(vegetation-row(x,12),par(25)));
      if(pilot)return(list(out=rbind(upstream,dr),inlets=NULL))
      gw<-mx(row(x,13),cons(0));
      r<-mx(row(x,14),cons(0));
      qg<-div(mul(gw,gw),mul(ref,par(20)));
      eg<-div(mul(mul(par(21),gw),mx(ep-ez-aux$e,cons(0))),gw+ref);
      c<-par(28)+mul(cons(1)-par(28),sig(div(div(row(x,9),par(26))-par(
      29)+mul(par(31),clip(div(row(x,7),par(9)))),par(30))));
      bypass<-mul(mul(par(33),c),aux$q)
      inlets<-rbind(aux$q-bypass,bypass);
      if(is.null(collectors)) {
        c9<-cascade(row(x,15:(14+m)),row(inlets,1),
        eta9);
        c1<-cascade(row(x,(15+m):ns),row(inlets,2),eta1)
      } else {
        c9<-list(dy=
        matrix(0,m,L),out=row(collectors,1));
        c1<-list(dy=matrix(0,2*m,L),out=row(collectors,2))
      };
      ratio<-div(r,par(35));
      exchange<-mul(par(36),pow(ratio,3.5));
      ir<-c9$out+.9*(par(37)+exchange);
      if(r[1]<=0)ir<-mx(ir,cons(0));
      qb<-mx(c1$out+.1*(par(37)+exchange),cons(0));
      modulation<-logD(mx(c,cons(1e-12)))+thermal+mul(par(41),logD(div(mx(
      r,cons(1e-3)),par(35))));
      qr<-.25*mul(mul(r,pow(ratio,4)),expD(6*tanhD(modulation/6)));
      preloss<-qr+qb+mul(par(14),near$d)+qg;
      reported<-excess(preloss,par(42));
      list(out=rbind(upstream,dr-qg-eg,ir-qr,c9$dy,c1$dy,reported,eh+ez+
      aux$e+eg+crossprod(a,su),ir+qb-c9$out-c1$out,effective,dr,
      preloss-reported,preloss),inlets=inlets)
    }
    # Perform one forcing pass.
    # INPUT: pilot: true for reference recharge initialization.
    # OUTPUT: Reference recharge or augmented daily discharge.
    run<-function(pilot){
      N<-if(pilot)13 else ns+7;
      lim<-if(pilot)max(which(train))else n;
      y<-matrix(0,N,L);
      y[6:12,]<-rbind(.5*par(7),.7*par(9),.3*par(15),.3*par(26),.5*par(17),
      cons(mr),vego);
      if(!pilot){
        y[13,]<-ref;
        y[14,]<-.5*par(35)
      };
      out<-matrix(0,lim,L);
      recharge<-cons(0);
      next_h<-.001
      for(i in seq_len(lim)){
        rain<-f[i,1];
        temp<-f[i,2];
        pet<-cons(f[i,3]);
        warm<-sub(sub(cons(temp),off%o%as.vector(par(6))),par(1));
        cold<-warm[,1]<0;
        snow<-as.numeric(cold)%o%as.vector(par(3))*rain;
        melt<-add(mul(warm,par(2)),mul(par(5),pet));
        melt[cold,]<-0;
        liquid<-cons(rain*sum(a[!cold]));
        effective<-cons(rain)+(par(3)-cons(1))*rain*sum(a[cold]);
        tk<-mx(row(G,i),cons(0))+cons(273.15);
        thermal<--log(10)*247.8*(div(cons(1),tk-cons(140))-cons(1/153.15))-
        mul(par(40),sig(div(par(38)-cons(temp),par(39))));
        su<-mul(par(4),pet);
        prev<-y;
        step<-integrate(y,1,function(x,c)rates(x,pilot,pet,snow,melt,liquid,
        effective,thermal,su,row(veg,i),c),next_h,pilot);
        y<-step$y;
        next_h<-step$h;
        if(pilot){
          if(train[i])recharge<-recharge+row(y,13)-row(prev,
          13)
        }else out[i,]<-y[ns+1,]-prev[ns+1,]
      };
      if(pilot)recharge else out
    }
    ref<-mul(mx(run(TRUE)/nd,cons(1e-6)),par(20));
    out<-run(FALSE)
  }
  J<-out[,-1,drop=FALSE];
  if(joint&&!is.null(chain))J<-J%*%chain
  stopifnot(all(is.finite(out)),all(is.finite(J)));
  list(q=out[,1],j=J)
}

# Interface shared with the checkpointed language benchmark.
# Expose the coupled model through the benchmark interface.
# INPUT: f,z,a: forcing and bands; parameters: native coordinates; plus:
#   model flag; rtol,atol: tolerances; jacobian: tangent flag.
# OUTPUT: Daily q and native analytical J.
cart_sparse_sim <- function(f,z,a,parameters,plus=FALSE,rtol=.001,
atol=.001,jacobian=TRUE) {
  stopifnot(length(parameters)==if(plus) 42 else 10)
  r <- cart_matrix_sim(f,z,a,parameters,jacobian,rtol,atol)
  list(q=r$q,J=r$j)
}
cart_matrix_sim <- compiler::cmpfun(cart_matrix_sim)
