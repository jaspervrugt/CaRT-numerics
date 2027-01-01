! CaRT numerical paper: model implementation.
! INPUT ARGUMENTS:
! f : Daily forcing [precipitation, temperature, PET, training].
! z, a : Five elevation-band heights (m) and area fractions.
! p : Ten CaRT or 37 decoded CaRT+ model coordinates.
! OUTPUT ARGUMENTS:
! q : Simulated discharge (mm per reporting interval).
! J : Analytical discharge Jacobian in the input coordinates.
! Spin-up anchors are held fixed in derivative replays.

! Independent sequential daily CaRT10 and CaRT27 port.
module SEQ_MOD
use iso_fortran_env, only: real64
use iso_c_binding, only: c_double
implicit none
integer,parameter::dp=real64,L=NLANE
type :: dual
 real(dp)::v=0._dp,d(L)=0._dp
end type
interface
 pure function em1(x) bind(C,name="expm1") result(y)
 import c_double
 real(c_double),value::x
 real(c_double)::y
 end function
 pure function lg1(x) bind(C,name="log1p") result(y)
 import c_double
 real(c_double),value::x
 real(c_double)::y
 end function
end interface
interface operator(+)
 module procedure add,addr,radd
end interface
interface operator(-)
 module procedure sub,subr,rsub,neg
end interface
interface operator(*)
 module procedure mul,mulr,rmul
end interface
interface operator(/)
 module procedure div,divr,rdiv
end interface
interface operator(**)
 module procedure pw
end interface
interface mx
 module procedure maxd,maxr
end interface
interface mn
 module procedure mind,minr
end interface
contains
elemental function c(v) result(x)
 real(dp),intent(in)::v
 type(dual)::x
 x%v=v;
 x%d=0
end function
elemental function neg(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z%v=-a%v;
 z%d=-a%d
end function
elemental function add(a,b) result(z)
 type(dual),intent(in)::a,b
 type(dual)::z
 z%v=a%v+b%v;
 z%d=a%d+b%d
end function
elemental function addr(a,b) result(z)
 type(dual),intent(in)::a
 real(dp),intent(in)::b
 type(dual)::z
 z=a+c(b)
end function
elemental function radd(a,b) result(z)
 real(dp),intent(in)::a
 type(dual),intent(in)::b
 type(dual)::z
 z=c(a)+b
end function
elemental function sub(a,b) result(z)
 type(dual),intent(in)::a,b
 type(dual)::z
 z%v=a%v-b%v;
 z%d=a%d-b%d
end function
elemental function subr(a,b) result(z)
 type(dual),intent(in)::a
 real(dp),intent(in)::b
 type(dual)::z
 z=a-c(b)
end function
elemental function rsub(a,b) result(z)
 real(dp),intent(in)::a
 type(dual),intent(in)::b
 type(dual)::z
 z=c(a)-b
end function
elemental function mul(a,b) result(z)
 type(dual),intent(in)::a,b
 type(dual)::z
 z%v=a%v*b%v;
 z%d=a%d*b%v+b%d*a%v
end function
elemental function mulr(a,b) result(z)
 type(dual),intent(in)::a
 real(dp),intent(in)::b
 type(dual)::z
 z=a*c(b)
end function
elemental function rmul(a,b) result(z)
 real(dp),intent(in)::a
 type(dual),intent(in)::b
 type(dual)::z
 z=c(a)*b
end function
elemental function div(a,b) result(z)
 type(dual),intent(in)::a,b
 type(dual)::z
 z%v=a%v/b%v;
 z%d=(a%d-z%v*b%d)/b%v
end function
elemental function divr(a,b) result(z)
 type(dual),intent(in)::a
 real(dp),intent(in)::b
 type(dual)::z
 z=a/c(b)
end function
elemental function rdiv(a,b) result(z)
 real(dp),intent(in)::a
 type(dual),intent(in)::b
 type(dual)::z
 z=c(a)/b
end function
elemental function expD(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z%v=exp(a%v);
 z%d=z%v*a%d
end function
elemental function expm1D(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z%v=em1(a%v);
 z%d=exp(a%v)*a%d
end function
elemental function logD(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z%v=log(a%v);
 z%d=a%d/a%v
end function
elemental function log1pD(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z%v=lg1(a%v);
 z%d=a%d/(1+a%v)
end function
elemental function tanhD(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z%v=tanh(a%v);
 z%d=(1-z%v*z%v)*a%d
end function
elemental function sqrtD(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z%v=sqrt(a%v);
 z%d=a%d/(2*z%v)
end function
elemental function pw(a,b) result(z)
 type(dual),intent(in)::a
 real(dp),intent(in)::b
 type(dual)::z
 z%v=a%v**b;
 z%d=b*a%v**(b-1)*a%d
end function
elemental function maxd(a,b) result(z)
 type(dual),intent(in)::a,b
 type(dual)::z
 z=a;
 if(a%v<b%v)z=b
end function
elemental function mind(a,b) result(z)
 type(dual),intent(in)::a,b
 type(dual)::z
 z=a;
 if(b%v<a%v)z=b
end function
elemental function maxr(a,b) result(z)
 type(dual),intent(in)::a
 real(dp),intent(in)::b
 type(dual)::z
 z=mx(a,c(b))
end function
elemental function minr(a,b) result(z)
 type(dual),intent(in)::a
 real(dp),intent(in)::b
 type(dual)::z
 z=mn(a,c(b))
end function
elemental function bound(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 z=mn(mx(a,0._dp),1._dp)
end function
elemental function sig(a) result(z)
 type(dual),intent(in)::a
 type(dual)::z
 if(a%v>=0)then
 z=1._dp/(1._dp+expD(-a))
 else
 z=expD(a)/(1._dp+expD(a))
 endif
end function
elemental function rel(s,k) result(z)
 type(dual),intent(in)::s,k
 type(dual)::z
 z=-s*expm1D(-.25_dp*log1pD(k*s**4._dp))
end function
subroutine snow(f,z,a,tt,cf,sf,lapse,rp,out)
 real(dp),intent(in)::f(:,:),z(5),a(5)
 type(dual),intent(in)::tt,cf,sf,lapse,rp
 type(dual),intent(out)::out(size(f,1))
 type(dual)::s(5),warm,melt,flux
 real(dp)::avg,rain
 integer::i,k
 s=c(0._dp);
 out=c(0._dp);
 avg=sum(a*z)
 do i=1,size(f,1)
  do k=1,5
   warm=f(i,2)-lapse*((z(k)-avg)/1000._dp)-tt
   if(warm%v<0)then
    s(k)=s(k)+sf*f(i,1);
    melt=c(0._dp);
    rain=0
   else
    melt=cf*warm+rp*f(i,3);
    rain=f(i,1)
   endif
   flux=melt
   if(melt%v>s(k)%v)flux=melt*(s(k)/melt)
   s(k)=mx(s(k)-flux,0._dp);
   out(i)=out(i)+a(k)*(flux+rain)
  enddo
 enddo
end subroutine
function integuh(t,b,sym) result(z)
 real(dp),intent(in)::t
 type(dual),intent(in)::b
 logical,intent(in)::sym
 type(dual)::z,u
 z=c(0._dp);
 if(t<=0)return
 u=t/b
 if(.not.sym)then
  if(u%v>1)then
   z=t-b*(1._dp-1._dp/3.5_dp)
  else
   z=b*u**3.5_dp/3.5_dp
  endif
 else if(u%v<=1)then
  z=b*u**3.5_dp/7._dp
 else if(u%v<2)then
  z=t-b+b*(2._dp-u)**3.5_dp/7._dp
 else
  z=t-b
 endif
end function
subroutine route(v,b,sym,out)
 type(dual),intent(in)::v(:),b
 logical,intent(in)::sym
 type(dual),intent(out)::out(size(v))
 type(dual),allocatable::w(:)
 integer::n,m,i,k
 n=size(v);
 m=ceiling(b%v*merge(2,1,sym))+1
 allocate(w(m));
 out=c(0._dp)
 do k=1,m
  w(k)=integuh(real(k,dp),b,sym)-2._dp*integuh(real(k-1,dp),b,sym)+ &
      & integuh(real(k-2,dp),b,sym)
 enddo
 do i=1,n
  do k=1,min(i,m)
   out(i)=out(i)+w(k)*v(i-k+1)
  enddo
 enddo
end subroutine
subroutine groundwater(s,g,r,q)
 type(dual),intent(inout)::s
 type(dual),intent(in)::g,r
 type(dual),intent(out)::q
 type(dual)::gg,y,comp,ratio,den
 gg=mx(g,0._dp);
 y=gg*r
 if(y%v<.04_dp)then
  comp=y*(1._dp/3-y*(2._dp/15-y*(17._dp/315-y*62._dp/2835._dp)))
 else
  comp=1._dp-tanhD(sqrtD(y))/sqrtD(y)
 endif
 ratio=1._dp-comp;
 den=1._dp+r*s*ratio
 q=(r*s*s*ratio+y*s*ratio+gg*comp)/den;
 s=(s+gg*ratio)/den
end subroutine
subroutine cart10(f,z,a,p,fixed,anchors,out)
 real(dp),intent(in)::f(:,:),z(5),a(5)
 type(dual),intent(in)::p(10)
 logical,intent(in)::fixed
 real(dp),intent(inout)::anchors(7)
 type(dual),intent(out)::out(size(f,1))
 type(dual)::cap,x4,x3,tau,x2,half,h,s,r,w,q,qg,gb,rate
 type(dual)::liquid(size(f,1)),d(size(f,1)),g(size(f,1)),main(size(f,1)), &
     & bypass(size(f,1))
 integer::n,i
 n=size(f,1);
 cap=expD(p(1));
 x4=p(2);
 x3=expD(p(3));
 tau=expD(p(4));
 x2=p(5)
 call snow(f,z,a,p(7),expD(p(8)),p(9),expD(p(10)),c(0._dp),liquid)
 half=.5_dp*(4._dp/9)**4*expD(p(6))/cap**4._dp
 if(.not.fixed)then
  s=.7_dp*cap;
  call prod(s,min(n,1460),.true.);
  anchors(1)=s%v
 endif
 s=c(anchors(1));
 call prod(s,n,.false.)
 call route(d,x4,.false.,main);
 call route(d,x4,.true.,bypass);
 h=.5_dp/x3**4._dp
 if(.not.fixed)then
  r=.5_dp*x3
  do i=1,min(n,730)
   call quick(r,i,q)
  enddo
  anchors(2)=r%v
 endif
 gb=c(0._dp)
 do i=1,n
  if(f(i,4)/=0)gb=gb+g(i)
 enddo
 gb=mx(gb/real(count(f(:,4)/=0),dp),1.e-6_dp);
 rate=1._dp/(gb*tau*tau)
 if(.not.fixed)then
  w=gb*tau;
  anchors(3)=w%v
 endif
 w=c(anchors(3));
 r=c(anchors(2))
 do i=1,n
  call quick(r,i,q);
  call groundwater(w,g(i),rate,qg);
  out(i)=q+qg
 enddo
 contains
 subroutine prod(s,steps,spin)
 type(dual),intent(inout)::s
 integer,intent(in)::steps
 logical,intent(in)::spin
 type(dual)::pn,en,v,tp,te,ad,ev
 integer::ii
 do ii=1,steps
  if(spin)s=s-rel(s,half)
  pn=mx(liquid(ii)-f(ii,3),0._dp);
  en=mx(f(ii,3)-liquid(ii),0._dp)
  v=s/cap;
  tp=tanhD(pn/cap);
  te=tanhD(en/cap)
  ad=cap*(1._dp-v*v)*tp/(1._dp+v*tp);
  ev=s*(2._dp-v)*te/(1._dp+(1._dp-v)*te)
  s=s-ev+ad
  if(spin)then
   g(ii)=rel(s,half)
  else
   g(ii)=rel(s,2._dp*half)
  endif
  s=s-g(ii);
  d(ii)=pn-ad
 enddo
 end subroutine
 subroutine chain(s,u,v,e,hh,steps,q,di)
 type(dual),intent(inout)::s
 type(dual),intent(in)::u,v,e,hh
 integer,intent(in)::steps
 type(dual),intent(out)::q,di
 type(dual)::before,after,x,mid,dr
 integer::k
 q=c(0._dp);
 di=c(0._dp)
 do k=1,steps
  before=rel(s,hh);
  s=s-before;
  x=e*(s/x3)**3.5_dp
  mid=mx(s+.5_dp*(u+.9_dp*x),0._dp);
  x=e*(mid/x3)**3.5_dp
  s=mx(s+u+.9_dp*x,0._dp);
  after=rel(s,hh);
  s=s-after
  dr=mx(v+(1._dp-.9_dp)*x,0._dp);
  di=di+dr;
  q=q+before+after+dr
 enddo
 end subroutine
 subroutine quick(s,i,q)
 type(dual),intent(inout)::s
 integer,intent(in)::i
 type(dual),intent(out)::q
 type(dual)::u,v,fi,co,fq,cq,fd,cd,nxt,di,total
 u=.9_dp*main(i);
 v=(1._dp-.9_dp)*bypass(i)
 fi=s;
 co=s
 call chain(fi,u/4._dp,v/4._dp,x2/4._dp,h/4._dp,4,fq,fd)
 call chain(co,u/2._dp,v/2._dp,x2/2._dp,h/2._dp,2,cq,cd)
 nxt=(4._dp*fi-co)/3._dp;
 q=(4._dp*fq-cq)/3._dp;
 di=(4._dp*fd-cd)/3._dp;
 total=nxt+q-di
 if(x2%v<=0.and.(nxt%v<0.or.di%v<0.or.q%v<di%v.or.di%v>v%v.or.total%v>s%v+ &
     & u%v))then
  nxt=fi;
  q=fq
 endif
 s=mx(nxt,0._dp)
 end subroutine
end subroutine
subroutine surface(s,rain,demand,cap,b,out,e)
 type(dual),intent(inout)::s
 type(dual),intent(in)::rain,demand,cap,b
 type(dual),intent(out)::out,e
 type(dual)::net,eb,free,spill,tc,t0,t,x,psi,drain,overflow,ev
 logical::over,empty
 net=rain-demand;
 eb=-expm1D(-b);
 free=s*(1._dp-eb)+net*eb/b
 over=net%v>=0.and.free%v>cap%v;
 spill=mx(net-b*cap,1.e-12_dp);
 tc=mn(log1pD(b*mx(cap-s,0._dp)/spill)/b,1._dp)
 t0=log1pD(b*s/mx(-net,1.e-12_dp))/b;
 empty=net%v<0.and.t0%v<1
 t=c(1._dp)
 if(over)t=tc
 if(empty)t=t0
 x=b*t
 if(x%v<.05_dp)then
  psi=x*(.5_dp-x*(1._dp/6-x*(1._dp/24-x/120._dp)))
 else
  psi=1._dp+expm1D(-x)/x
 endif
 drain=-s*expm1D(-x)+net*t*psi;
 overflow=c(0._dp);
 ev=demand;
 s=free
 if(over)then
  drain=drain+b*cap*(1._dp-tc);
  overflow=spill*(1._dp-tc);
  s=cap
 endif
 if(empty)then
  ev=demand*t0+rain*(1._dp-t0);
  s=c(0._dp)
 endif
 out=overflow+drain;
 e=mx(demand-ev,0._dp)
end subroutine
subroutine pareto(s,rain,demand,cap,perc,shape,net,run,g,ev)
 type(dual),intent(inout)::s
 type(dual),intent(in)::rain,demand,cap,perc,shape
 logical,intent(in)::net
 type(dual),intent(out)::run,g,ev
 type(dual)::input,pot,inter,def,ex,ratio,retained,d2,resp
 input=rain;
 pot=demand;
 inter=c(0._dp)
 if(net)then
  input=mx(rain-demand,0._dp);
  pot=mx(demand-rain,0._dp);
  inter=mn(rain,demand)
 endif
 def=mx(1._dp-bound(s/cap),1.e-7_dp);
 ex=shape+1._dp;
 ratio=input/(ex*cap*expD(logD(def)/ex))
 if(ratio%v>=1)then
  retained=cap*def
 else
  retained=-cap*def*expm1D(ex*log1pD(-ratio))
 endif
 retained=mn(retained,input);
 d2=def*def;
 resp=tanhD(pot/cap)
 ev=mn(cap*(1._dp-d2)*resp/(1._dp+d2/def*resp),s)
 s=s+retained-ev;
 g=rel(s,perc/cap**4._dp);
 s=s-g;
 run=input-retained;
 ev=ev+inter
end subroutine
elemental function decay(r) result(y)
 type(dual),intent(in)::r
 type(dual)::y
 if(r%v<.001_dp)then
  y=r*(1._dp-r/2._dp+r*r/6._dp)
 else
  y=-expm1D(-r)
 endif
end function
subroutine zone(s,rain,demand,cap,t,run,q,ev)
 type(dual),intent(inout)::s
 type(dual),intent(in)::rain,demand,cap,t
 type(dual),intent(out)::run,q,ev
 type(dual)::v,rec,inp,dr,rate,de,x,nxt,fac,integ,wet,eq,den,ratio,y
 v=s/cap;
 rec=1._dp/t;
 inp=mx(rain-demand,0._dp)
 if(demand%v>rain%v)then
  dr=(demand-rain)/cap;
  rate=2._dp*dr+rec;
  de=decay(rate);
  x=v*(dr/rate)*de
  nxt=v*(1._dp-de)/(1._dp-x)
  if(abs(x%v)<.001_dp)then
   fac=1._dp+x/2._dp+x*x/3._dp
  else
   fac=-log1pD(-x)/x
  endif
  integ=v*(de/rate)*fac;
  run=c(0._dp)
 else
  wet=inp/cap;
  rate=sqrtD(rec*rec+4._dp*wet*wet);
  eq=2._dp*wet/(rec+rate)
  den=2._dp*wet*v+rec+rate;
  ratio=2._dp*wet*(v-eq)/den;
  de=decay(rate)
  nxt=eq+(v-eq)*(1._dp-ratio)*(1._dp-de)/(1._dp-ratio*(1._dp-de));
  y=ratio*de/(1._dp-ratio)
  if(abs(y%v)<.001_dp)then
   fac=1._dp-y/2._dp+y*y/3._dp
  else
   fac=log1pD(y)/y
  endif
  integ=eq+2._dp*(v-eq)*de/(den*(1._dp-ratio))*fac;
  run=inp-cap*(nxt-v)-cap*rec*integ
 endif
 q=cap*rec*integ;
 ev=rain-run-q-(cap*nxt-s);
 s=cap*nxt
end subroutine
elemental function channel(q,cap) result(z)
 type(dual),intent(in)::q,cap
 type(dual)::z,x
 z=q;
 if(q%v<0)return
 x=q/cap
 if(x%v<.001_dp)then
  z=.5_dp*q*x
 else
  z=q+cap*expm1D(-x)
 endif
end function
subroutine soilheat(f,tg,out)
 real(dp),intent(in)::f(:,:)
 type(dual),intent(in)::tg
 type(dual),intent(out)::out(size(f,1))
 integer::n,k,i
 real(dp)::avg,old,oldd,t,v,dv,an
 n=size(f,1);
 avg=sum(f(:,2),mask=f(:,4)/=0)/count(f(:,4)/=0)
 out=c(avg);
 old=0;
 oldd=0;
 t=tg%v
 do k=1,min(n,365)
  v=erfc(sqrt(t/k));
  dv=-exp(-t/k)/sqrt(acos(-1._dp)*t*k)
  do i=k,n
   an=f(i-k+1,2)-avg;
   out(i)%v=out(i)%v+(v-old)*an;
   out(i)%d=out(i)%d+(dv-oldd)*an*tg%d
  enddo
  old=v;
  oldd=dv
 enddo
end subroutine
subroutine cart27(f,z,a,p,fixed,anchors,out)
 real(dp),intent(in)::f(:,:),z(5),a(5)
 type(dual),intent(in)::p(37)
 logical,intent(in)::fixed
 real(dp),intent(inout)::anchors(7)
 type(dual),intent(out)::out(size(f,1))
 type(dual)::cap,x4,x3,tau,x2,kp,tt,cf,sfcf,w,cz,tz,kv,le,b,cu,tu,loss,cd, &
     & gamma,jext,rp,pstar,af,ct,tth,lams,lapse,amin,thc,sth,tf,sf,tg,tv, &
     & sv,tauv
 type(dual)::veg(size(f,1)),demand(size(f,1)),liquid(size(f,1)),heat(size( &
     & f,1)),run(size(f,1)),g(size(f,1)),rem(size(f,1)),slow(size(f,1)), &
     & active(size(f,1))
 type(dual)::bypass(size(f,1)),routed(size(f,1)),direct(size(f,1)),mult( &
     & size(f,1)),routein(size(f,1))
 type(dual)::start,mem,de,gain,tail,u,s,zz,wet,d,ad,ev,gb,rate,gw0,gw,r,q, &
     & release,exchange,du,dg,dr
 integer::n,spin,year,i
 n=size(f,1);
 spin=min(n,1460);
 year=min(n,365)
 cap=p(1);
 x4=p(2);
 x3=p(3);
 tau=p(4);
 x2=p(5);
 kp=(4._dp/9)**4*p(6);
 tt=p(7);
 cf=p(8);
 sfcf=p(9);
 w=p(10);
 cz=p(11);
 tz=p(12);
 kv=p(13);
 le=p(14);
 b=p(15);
 cu=p(16);
 tu=p(17);
 loss=p(18);
 cd=p(19);
 gamma=p(20);
 jext=p(21);
 rp=p(22);
 pstar=p(23);
 af=p(24);
 ct=p(25);
 tth=p(26);
 lams=p(27);
 lapse=p(28);
 amin=p(29);
 thc=p(30);
 sth=p(31);
 tf=p(32);
 sf=p(33);
 tg=p(34);
 tv=p(35);
 sv=p(36);
 tauv=p(37)
 start=c(0._dp)
 do i=1,n
  veg(i)=sig((f(i,2)-tv)/sv);
  if(i<=year)start=start+veg(i)/real(year,dp)
 enddo
 mem=c(0._dp);
 de=expD(-1._dp/tauv);
 gain=1._dp-de;
 tail=gain*expD(-2048._dp/tauv)
 do i=1,n
  mem=de*mem+gain*(veg(i)-start)
  if(i>2048)mem=mem-tail*(veg(i-2048)-start)
  demand(i)=f(i,3)*(1._dp-kv*(1._dp-bound(start+mem)))
 enddo
 call snow(f,z,a,tt,cf,sfcf,lapse,rp,liquid);
 call soilheat(f,tg,heat)
 if(.not.fixed)then
  u=.5_dp*cu;
  s=.7_dp*cap;
  zz=.3_dp*cz;
  wet=.3_dp*ct
  do i=1,spin
   call upstream(u,s,zz,wet,i)
  enddo
  anchors(1:4)=[u%v,min(s%v,cap%v),zz%v,wet%v]
 endif
 u=c(anchors(1));
 s=c(anchors(2));
 zz=c(anchors(3));
 wet=c(anchors(4))
 do i=1,n
  call upstream(u,s,zz,wet,i)
 enddo
 if(.not.fixed)then
  d=.5_dp*cd
  do i=1,spin
   call pareto(d,run(i),rem(i),cd,c(0._dp),c(1._dp),.false.,dr,dg,du)
  enddo
  anchors(5)=d%v
 endif
 d=c(anchors(5))
 do i=1,n
  call pareto(d,run(i),rem(i),cd,c(0._dp),c(1._dp),.false.,dr,ad,ev)
  run(i)=dr;
  g(i)=g(i)+ad;
  rem(i)=mx(rem(i)-ev,0._dp)
 enddo
 gb=c(0._dp)
 do i=1,n
  if(f(i,4)/=0)gb=gb+g(i)
 enddo
 gb=mx(gb/real(count(f(:,4)/=0),dp),1.e-6_dp);
 rate=1._dp/(gb*tau*tau)
 if(.not.fixed)then
  gw0=gb*tau;
  anchors(6)=gw0%v
 endif
 gw0=c(anchors(6));
 gw=gw0
 do i=1,n
  gw=gw-uptake(gw,i);
  call groundwater(gw,g(i),rate,q);
  gw=gw-uptake(gw,i);
  slow(i)=slow(i)+q
  bypass(i)=run(i)*gamma*active(i);
  routein(i)=run(i)-bypass(i)
  mult(i)=logD(active(i))-log(10._dp)*247.8_dp*(1._dp/(mx(heat(i),0._dp)+ &
      & 133.15_dp)-1._dp/153.15_dp)-af*sig((tf-f(i,2))/sf)
 enddo
 call route(routein,x4,.false.,routed);
 call route(bypass,x4,.true.,direct)
 release=.25_dp/x3**4._dp;
 exchange=x2*(30._dp/x3)**3.5_dp
 if(.not.fixed)then
  r=.5_dp*x3
  do i=1,min(n,730)
   call quick(r,i,q)
  enddo
  anchors(7)=r%v
 endif
 r=c(anchors(7))
 do i=1,n
  call quick(r,i,q);
  out(i)=channel(q+slow(i),loss)
 enddo
 contains
 subroutine upstream(u,s,zz,wet,i)
 type(dual),intent(inout)::u,s,zz,wet
 integer,intent(in)::i
 type(dual)::rain,e,excess,sb,wb,rr,gg,ev0,zr,zq,ze,wr,wq,we
 call surface(u,liquid(i),demand(i),cu,1._dp/tu,rain,e);
 excess=channel(mx(rain-e,0._dp),pstar);
 sb=s;
 wb=wet
 call pareto(s,rain-excess,e,cap,kp,b,.true.,rr,gg,ev0)
 call zone(zz,rain-excess,e,cz,tz,zr,zq,ze);
 call zone(wet,rain-excess,e,ct,tth,wr,wq,we)
 active(i)=amin+(1._dp-amin)*sig((.5_dp*(wb+wet)/ct-thc+lams*bound(.5_dp*( &
     & sb+s)/cap))/sth)
 run(i)=(1._dp-w)*rr+w*zr+excess;
 g(i)=(1._dp-w)*gg;
 rem(i)=mx(e-((1._dp-w)*ev0+w*ze),0._dp);
 slow(i)=w*zq
 end subroutine
 function uptake(s,i) result(ev)
 type(dual),intent(in)::s
 integer,intent(in)::i
 type(dual)::ev
 ev=-s*expm1D(-.5_dp*le*rem(i)/(s*expD(-.25_dp*le*rem(i)/(s+gw0))+gw0))
 end function
 subroutine chain27(s,ns,u,v,i,q)
 type(dual),intent(inout)::s
 integer,intent(in)::ns,i
 type(dual),intent(in)::u,v
 type(dual),intent(out)::q
 type(dual)::a0,b0,e,h,k0,q1,q2,e1,ex,nxt,di
 integer::k
 q=c(0._dp);
 a0=u/real(ns,dp);
 b0=v/real(ns,dp);
 e=exchange/real(ns,dp);
 h=.5_dp*release/real(ns,dp)
 k0=4._dp*h*expD(6._dp*tanhD(mult(i)/6._dp))
 do k=1,ns
  q1=-s*expm1D(-log1pD(k0*s**4._dp)/4._dp);
  s=s-q1
  e1=e*(mx(s,0._dp)/30._dp)**3.5_dp;
  ex=e*(mx(s+.5_dp*(a0+.9_dp*e1),0._dp)/30._dp)**3.5_dp
  nxt=mx(s+a0+.9_dp*ex,0._dp);
  di=mx(b0+.1_dp*ex,0._dp)
  q2=-nxt*expm1D(-log1pD(k0*nxt**4._dp)/4._dp);
  s=nxt-q2;
  q=q+q1+q2+di
 enddo
 end subroutine
 subroutine quick(s,i,q)
 type(dual),intent(inout)::s
 integer,intent(in)::i
 type(dual),intent(out)::q
 type(dual)::u,v,fi,co,fq,cq,nxt
 u=routed(i)+.9_dp*jext;
 v=direct(i)+.1_dp*jext
 fi=s;
 co=s
 call chain27(fi,4,u,v,i,fq);
 call chain27(co,2,u,v,i,cq)
 nxt=(4._dp*fi-co)/3._dp;
 q=(4._dp*fq-cq)/3._dp;
 s=nxt+mx(-nxt,0._dp)
 end subroutine
end subroutine
! Integrate daily sequential CaRT or CaRT+ with detached anchors.
! INPUT ARGUMENTS:
! f: N-by-4 forcing (P, T, PET, training indicator).
! z, a: Five band elevations (m) and area fractions.
! p: 10 encoded CaRT or 37 physical CaRT+ coordinates.
! fixed: Replay from supplied initial anchors when true.
! anchors: Seven initialization values, updated on a pilot pass.
! OUTPUT ARGUMENTS:
! q: N daily discharge depths (mm).
! j: N-by-L analytical sensitivities, where L is 0, 10 or 37.
subroutine simulate(f,z,a,p,fixed,anchors,q,j)
 real(dp),intent(in)::f(:,:),z(5),a(5),p(:)
 logical,intent(in)::fixed
 real(dp),intent(inout)::anchors(7)
 real(dp),intent(out)::q(size(f,1)),j(size(f,1),L)
 type(dual)::par(size(p)),out(size(f,1))
 integer::i
 par=c(p)
 do i=1,min(L,size(p))
  par(i)%d(i)=1._dp
 enddo
 if(size(p)==10)then
  call cart10(f,z,a,par,fixed,anchors,out)
 else
  call cart27(f,z,a,par,fixed,anchors,out)
 endif
 q=out%v
 do i=1,size(q)
  j(i,:)=out(i)%d
 enddo
end subroutine
end module

