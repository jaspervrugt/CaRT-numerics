! ========================================================================
! SAGEhydrology | Fortran model source
! File: Fortran/rk2_ar/cartplus/cartplus_rk2_ar.f90
!
! Independent model equations, analytic tangents and numerical support.
!
! SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
! Upstream model: Xia (2026). See the native model license notices.
! ========================================================================

module dual_math
 use iso_fortran_env, only: real64,int64
 implicit none
 integer, parameter :: dp=real64, L=NLANE
 type :: dual
   real(dp) :: v=0._dp
   integer(int64)::mask=0
   real(dp),allocatable::d(:)
 end type
 interface operator(+)
   module procedure add
 end interface
 interface operator(-)
   module procedure sub,neg
 end interface
 interface operator(*)
   module procedure mul
 end interface
 interface operator(/)
   module procedure div
 end interface
 contains
 ! Return a native derivative from a compact, dependency-indexed array.
 ! INPUT: x (dual), k (one-based native index). OUTPUT: scalar derivative.
 elemental function getd(x,k) result(v)
 type(dual),intent(in)::x
 integer,intent(in)::k
 real(dp)::v
 v=0
 if(btest(x%mask,k-1))v=x%d(popcnt(iand(x%mask, &
     ishft(1_int64,k-1)-1_int64))+1)
 end function

 ! Seed a single native derivative. No dense derivative array is formed.
 elemental function seed(v,k,d) result(x)
 real(dp),intent(in)::v,d
 integer,intent(in)::k
 type(dual)::x
 x%v=v
#ifdef PRIMAL_ONLY
 x%mask=0
 allocate(x%d(0))
#else
 x%mask=ibset(0_int64,k-1)
 allocate(x%d(1))
 x%d(1)=d
#endif
 end function

 ! Derivative support union and analytic scalar operation.
 ! INPUT: x,y (dual operands); v (primal result); op (operation code).
 ! OUTPUT: z (compact dual with exactly the union of both supports).
 pure function merge_dual(x,y,v,op) result(z)
 type(dual),intent(in)::x,y
 real(dp),intent(in)::v
 integer,intent(in)::op
 type(dual)::z
 integer(int64)::todo
 integer::k,i
 real(dp)::a,b
 z%v=v
 z%mask=ior(x%mask,y%mask)
 allocate(z%d(popcnt(z%mask)))
 todo=z%mask
 i=0
 do while(todo/=0)
   k=trailz(todo)+1
   i=i+1
   a=getd(x,k)
   b=getd(y,k)
   select case(op)
   case(1)
     z%d(i)=a+b
   case(2)
     z%d(i)=a-b
   case(3)
     z%d(i)=a*y%v+b*x%v
   case(4)
     z%d(i)=(a-v*b)/y%v
   end select
   todo=ibclr(todo,k-1)
 enddo
 end function

 ! Scale derivatives analytically; retain their complete structural support.
 elemental function chain(v,x,a) result(z)
 real(dp),intent(in)::v,a
 type(dual),intent(in)::x
 type(dual)::z
 z%v=v
 z%mask=x%mask
 z%d=a*x%d
 end function

 ! Extract only selected routing lanes, in increasing native order.
 pure function extract(x,keys) result(d)
 type(dual),intent(in)::x
 integer,intent(in)::keys(:)
 real(dp)::d(size(keys))
 integer::i
 do i=1,size(keys)
   d(i)=getd(x,keys(i))
 enddo
 end function

 ! Assign a compact static routing support to a scalar.
 pure function pack_dual(v,keys,d) result(x)
 real(dp),intent(in)::v,d(:)
 integer,intent(in)::keys(:)
 type(dual)::x
 integer::i
 x%v=v
 do i=1,size(keys)
   x%mask=ibset(x%mask,keys(i)-1)
 enddo
 x%d=d
 end function

 ! Compare candidate error over the structural union only; the original
 ! dense denominator remains in the caller.
 pure subroutine accumulate_error(x,y,rtol,atol,squared)
 type(dual),intent(in)::x,y
 real(dp),intent(in)::rtol,atol
 real(dp),intent(inout)::squared
 integer(int64)::todo
 integer::k
 real(dp)::a,b,r
 todo=ior(x%mask,y%mask)
 do while(todo/=0)
   k=trailz(todo)+1
   a=getd(x,k)
   b=getd(y,k)
   r=(a-b)/(atol+rtol*abs(a))
   squared=squared+r*r
   todo=ibclr(todo,k-1)
 enddo
 end subroutine

 ! Construct a constant dual number with zero derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! v : Primal numerical value or incoming depth series.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Dual constant.
 elemental function c(v) result(x)
 real(dp),intent(in)::v
 type(dual)::x
 x%v=v
 allocate(x%d(0))
 end function
 ! Add values and their forward derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Sum with propagated derivatives.
 elemental function add(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v+y%v
 z=merge_dual(x,y,z%v,1)
 end function
 ! Subtract values and their forward derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Difference with propagated derivatives.
 elemental function sub(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v-y%v
 z=merge_dual(x,y,z%v,2)
 end function
 ! Negate a dual number and its derivatives.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Negated dual scalar.
 elemental function neg(x) result(z)
 type(dual),intent(in)::x
 type(dual)::z
 z%v=-x%v
 z=chain(z%v,x,-1._dp)
 end function
 ! Multiply values using the product rule.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Product with propagated derivatives.
 elemental function mul(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v*y%v
 z=merge_dual(x,y,z%v,3)
 end function
 ! Divide values using the quotient rule.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Quotient with propagated derivatives.
 elemental function div(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v/y%v
 z=merge_dual(x,y,z%v,4)
 end function
 ! Evaluate the exponential and its analytic derivative.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Dual exponential.
 elemental function ex(x) result(z)
 type(dual),intent(in)::x
 type(dual)::z
 z%v=exp(x%v)
 z=chain(z%v,x,z%v)
 end function
 ! Raise a positive base to a power and propagate derivatives.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! k : Power exponent or stage count.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Power and its forward derivatives.
 elemental function pw(x,k) result(z)
 type(dual),intent(in)::x
 real(dp),intent(in)::k
 type(dual)::z
 z%v=x%v**k
 z=chain(z%v,x,k*x%v**(k-1))
 end function
 ! Select the smaller primal value and its derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Selected dual scalar.
 elemental function lo(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z=x
 if(x%v>y%v)z=y
 end function
 ! Select the larger primal value and its derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Selected dual scalar.
 elemental function hi(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z=x
 if(x%v<y%v)z=y
 end function
end module
! CaRT+ current 42-slot packed model, independent Fortran equations.
module cartplus_model
 use dual_math
 use,intrinsic::ieee_arithmetic
 implicit none
 integer,parameter::m=16,ns=14+3*m
 real(dp),parameter::avail=.02_dp,trans=.01_dp,pi=acos(-1._dp)
 include 'dop853.inc'
 contains
 ! Evaluate the numerically stable logistic response.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Dimensionless response and derivatives.
 elemental function sig(x) result(y)
 type(dual),intent(in)::x
 type(dual)::y
 real(dp)::e
 if(x%v>=0)then
   e=exp(-x%v)
   y%v=1/(1+e)
 else
   e=exp(x%v)
   y%v=e/(1+e)
 endif
 y=chain(y%v,x,y%v*(1-y%v))
 end function
 ! Restrict a relative state to the interval [0, 1].
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Bounded dual scalar.
 elemental function cl(x) result(y)
 type(dual),intent(in)::x
 type(dual)::y
 y=lo(hi(x,c(0._dp)),c(1._dp))
 end function
 ! Evaluate the natural logarithm and derivative.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Dual logarithm.
 elemental function lg(x) result(y)
 type(dual),intent(in)::x
 type(dual)::y
 y%v=log(x%v)
 y=chain(y%v,x,1/x%v)
 end function
 ! Evaluate log(1+x) accurately near zero.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Logarithmic increment.
 elemental function lg1(x) result(y)
 type(dual),intent(in)::x
 type(dual)::y
 real(dp)::s
 s=1+x%v
 if(s==1)then
   y%v=x%v
 else
   y%v=log(s)*(x%v/(s-1))
 endif
 y=chain(y%v,x,1/s)
 end function
 ! Evaluate exp(x)-1 accurately near zero.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Accurate exponential decrement and derivatives when
 !   enabled.
 elemental function em1(x) result(y)
 type(dual),intent(in)::x
 type(dual)::y
 real(dp)::t
 t=x%v
 if(abs(t)<1.e-4_dp)then
   y%v=t*(1+t*(.5_dp+t*(1._dp/6+t*(1._dp/24+t/120))))
 else
   y%v=exp(t)-1
 endif
 y=chain(y%v,x,exp(t))
 end function
 ! Evaluate the hyperbolic tangent and its derivative.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Dual hyperbolic tangent.
 elemental function th(x) result(y)
 type(dual),intent(in)::x
 type(dual)::y
 y%v=tanh(x%v)
 y=chain(y%v,x,1-y%v**2)
 end function
 ! Simulate the selected CaRT formulation and optional sensitivities.
 !
 ! INPUT ARGUMENTS:
 ! f : N-by-4 daily forcing [P, T, PET, training]; mm, deg C, mm, 0/1.
 ! z : Five elevation-band heights (m).
 ! area : Five nonnegative elevation-band area fractions, summing to one.
 ! p : Ten CaRT encoded coordinates or 42 packed CaRT+ coefficients.
 ! rtol : Positive relative integration error tolerance.
 ! atol : Positive absolute integration error tolerance.
 ! out : Output buffer containing the computed depth or dual value series.
 !
 ! OUTPUT ARGUMENTS:
 ! out : N dual discharge values (mm/day); derivatives occupy compile-time
 !   NLANE lanes.
 subroutine simulate(f,z,area,p,rtol,atol,out)
 real(dp),intent(in)::f(:,:),z(5),area(5),p(42),rtol,atol
 type(dual),intent(out)::out(size(f,1))
 type(dual)::par(42),upland,rate,recharge,ref,vego,veg,potmelt(5), &
     & snowfall(5),warm(5),pet,liquid_rain,effective,thermal,sub_demand,tk
 type(dual),allocatable::ground(:),vegetation(:)
 real(dp)::offset(5),eta9(m),eta1(2*m),h0(2*m),h1(0:2*m),tt,rain,temp,mr, &
     & mt,old,dold,v,d,tg,an
 real(dp)::next_h
 logical::cold(5),pilot
 integer::i,j,n,nd,lag
 n=size(f,1)
 nd=count(f(:,4)==1._dp)
 if(nd==0)error stop 'empty training period'
 mr=max(sum(f(:,1),mask=f(:,4)==1)/nd,.1_dp)
 mt=sum(f(:,2),mask=f(:,4)==1)/nd
 par=c(p)
 do i=1,L
   par(i)=seed(p(i),i,1._dp)
 enddo
 allocate(ground(n),vegetation(n))
 ground=c(mt)
 tg=p(13)
 old=0
 dold=0
 do lag=1,min(n,365)
   v=erfc(sqrt(tg/lag))
   d=-exp(-tg/lag)/sqrt(pi*tg*lag)
   do i=lag,n
     an=f(i-lag+1,2)-mt
     ground(i)%v=ground(i)%v+(v-old)*an
#if NLANE > 0
     ground(i)=ground(i)+seed(0._dp,13,(d-dold)*an)
#endif
   enddo
   old=v
   dold=d
 enddo
 vegetation=sig((c(f(:,2))-par(23))/par(24))
 vego=c(0._dp)
 do i=1,min(n,365)
   vego=vego+vegetation(i)
 enddo
 vego=vego/c(real(min(n,365),dp))
 upland=c(1._dp)-par(14)
 rate=c(real(m,dp))/par(34)
 offset=(z-dot_product(area,z))/1000
 do i=0,m
   h1(i)=(real(i,dp)/m)**2.5_dp
 enddo
 h0(:m)=h1(1:m)-h1(0:m-1)
 do i=1,m
   eta9(i)=h0(i)/sum(h0(i:m))
 enddo
 do i=0,2*m
   tt=real(i,dp)/m
   if(tt<=1)then
      h1(i)=.5_dp*tt**2.5_dp
   else
      h1(i)=1-.5_dp*(2-tt)**2.5_dp
   endif
 enddo
 h0=h1(1:)-h1(:2*m-1)
 do i=1,2*m
   eta1(i)=h0(i)/sum(h0(i:))
 enddo
 recharge=c(0._dp)
 pilot=.true.
 call run_pass()
 ref=hi(recharge/c(real(nd,dp)),c(1.e-6_dp))*par(20)
 pilot=.false.
 call run_pass()
 contains
 ! Run the pilot recharge pass or the full discharge integration.
 !
 ! INPUT ARGUMENTS:
 ! None; uses enclosing model state and forcing.
 !
 ! OUTPUT ARGUMENTS:
 ! Updates captured recharge reference or output discharge series.
 subroutine run_pass()
 type(dual),allocatable::y(:),prev(:)
 integer::lim,Nstate,j,band
 Nstate=ns+7
 lim=n
 if(pilot)then
   Nstate=13
   lim=0
   do j=1,n
     if(f(j,4)==1)lim=j
   enddo
 endif
 next_h=.001_dp
 allocate(y(Nstate),prev(Nstate))
 y=c(0._dp)
 y(6)=c(.5_dp)*par(7)
 y(7)=c(.7_dp)*par(9)
 y(8)=c(.3_dp)*par(15)
 y(9)=c(.3_dp)*par(26)
 y(10)=c(.5_dp)*par(17)
 y(11)=c(mr)
 y(12)=vego
 if(.not.pilot)then
   y(13)=ref
   y(14)=c(.5_dp)*par(35)
 endif
 do j=1,lim
   rain=f(j,1)
   temp=f(j,2)
   pet=c(f(j,3))
   warm=c(temp)-c(offset)*par(6)-par(1)
   do band=1,5
     cold(band)=warm(band)%v<0
     snowfall(band)=c(0._dp)
     potmelt(band)=c(0._dp)
     if(cold(band))then
       snowfall(band)=par(3)*c(rain)
     else
       potmelt(band)=warm(band)*par(2)+par(5)*pet
     endif
   enddo
   liquid_rain=c(rain*sum(area,mask=.not.cold))
   effective=c(rain)+(par(3)-c(1._dp))*c(rain*sum(area,mask=cold))
   tk=hi(ground(j),c(0._dp))+c(273.15_dp)
   thermal=c(-log(10._dp)*247.8_dp)*(c(1._dp)/(tk-c(140._dp))-c(1/ &
       & 153.15_dp))-par(40)*sig((par(38)-c(temp))/par(39))
   sub_demand=par(4)*pet
   veg=vegetation(j)
   prev=y
   call integrate(y,1._dp)
   if(pilot)then
     if(f(j,4)==1)recharge=recharge+y(13)-prev(13)
   else
     out(j)=y(ns+1)-prev(ns+1)
   endif
 enddo
 end subroutine
 ! Evaluate hydrologic state derivatives for the current forcing.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! dy : Output state-derivative vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Augmented state-rate vector (including cumulative fluxes).
 subroutine rates(x,dy,collectors,inlets)
 type(dual),optional,intent(in)::collectors(2)
 type(dual),optional,intent(out)::inlets(2)
 type(dual),intent(in)::x(:)
 type(dual),intent(out)::dy(size(x))
 type(dual)::water(5),sub(5),melt(5),liquid,demand,eh,qh,fh,ep,qx,ps,qs, &
     & es,ds,qn,en,fn,qw,ew,fw,ez,fast,qa,ea,da,dr,gw,r,qg,eg,conn, &
     & bypass,u9,u1,ratio,exchange,ir,qb,modulation,qr,preloss,reported, &
     & subtot
 integer::band
 water=hi(x(1:5),c(0._dp))/c(avail)
 sub=lo(sub_demand,water)
 melt=lo(hi(water-sub,c(0._dp)),potmelt)
 liquid=liquid_rain
 subtot=c(0._dp)
 do band=1,5
   liquid=liquid+c(area(band))*melt(band)
   subtot=subtot+c(area(band))*sub(band)
 enddo
 demand=pet*(c(1._dp)-par(22)*(c(1._dp)-cl(x(12))))
 eh=lo(demand,hi(x(6),c(0._dp))/c(avail))
 qh=hi(x(6),c(0._dp))/par(8)
 fh=qh+hi(liquid-eh-qh,c(0._dp))*cl((x(6)/par(7)-c(1-trans))/c(trans))
 ep=hi(demand-eh,c(0._dp))
 qx=excess(hi(fh-ep,c(0._dp)),par(12))
 ps=fh-qx
 call pareto(x(7),ps,ep,par(9),par(11),par(10),.true.,qs,es,ds)
 call zone(x(8),ps,ep,par(15),par(16),qn,en,fn)
 call zone(x(9),ps,ep,par(26),par(27),qw,ew,fw)
 ez=upland*es+par(14)*en
 fast=qx+upland*qs+par(14)*qn
 call pareto(x(10),fast,hi(ep-ez,c(0._dp)),par(17),par(18),par(19), &
     & .false.,qa,ea,da)
 dr=upland*ds+da
 dy(:5)=snowfall-sub-melt
 dy(6)=liquid-eh-fh
 dy(7)=ps-qs-es-ds
 dy(8)=ps-qn-en-fn
 dy(9)=ps-qw-ew-fw
 dy(10)=fast-qa-ea-da
 dy(11)=c(0._dp)
 dy(12)=(veg-x(12))/par(25)
 if(pilot)then
   dy(13)=dr
   return
 endif
 gw=hi(x(13),c(0._dp))
 r=hi(x(14),c(0._dp))
 qg=gw*gw/(ref*par(20))
 eg=par(21)*gw*hi(ep-ez-ea,c(0._dp))/(gw+ref)
 conn=par(28)+(c(1._dp)-par(28))*sig((x(9)/par(26)-par(29)+par(31)*cl(x( &
     & 7)/par(9)))/par(30))
 bypass=par(33)*conn*qa
 if(present(inlets))inlets=[qa-bypass,bypass]
 if(present(collectors))then
   u9=collectors(1)
   u1=collectors(2)
   dy(15:ns)=c(0._dp)
 else
 call cascade(x(15:14+m),qa-bypass,eta9,dy(15:14+m),u9)
 call cascade(x(15+m:ns),bypass,eta1,dy(15+m:ns),u1)
 endif
 ratio=r/par(35)
 exchange=par(36)*pw(ratio,3.5_dp)
 ir=u9+c(.9_dp)*(par(37)+exchange)
 if(r%v<=0)ir=hi(ir,c(0._dp))
 qb=hi(u1+c(.1_dp)*(par(37)+exchange),c(0._dp))
 modulation=lg(hi(conn,c(1.e-12_dp)))+thermal+par(41)*lg(hi(r, &
     & c(1.e-3_dp))/par(35))
 qr=c(.25_dp)*r*pw(ratio,4._dp)*ex(c(6._dp)*th(modulation/c(6._dp)))
 preloss=qr+qb+par(14)*fn+qg
 reported=excess(preloss,par(42))
 dy(13)=dr-qg-eg
 dy(14)=ir-qr
 dy(ns+1)=reported
 dy(ns+2)=eh+ez+ea+eg+subtot
 dy(ns+3)=ir+qb-u9-u1
 dy(ns+4)=effective
 dy(ns+5)=dr
 dy(ns+6)=preloss-reported
 dy(ns+7)=preloss
 end subroutine
 ! Evaluate production/depression storage wetting, evaporation and drainage.
 !
 ! INPUT ARGUMENTS:
 ! store : Storage depth (mm), with optional derivative lanes.
 ! rain : Incoming water depth or rate for the current interval.
 ! pet : Potential evaporation depth or rate.
 ! cap : Storage capacity (mm) or flux scale for this operator.
 ! shape : Dimensionless infiltration/production shape parameter.
 ! perc : Percolation/recharge coefficient.
 ! net : Whether to subtract rainfall and PET before production.
 ! q : Discharge or runoff output (mm per interval).
 ! e : Evaporation/exchange coefficient according to this operator.
 ! d : Drainage output or derivative vector, as defined by the routine.
 !
 ! OUTPUT ARGUMENTS:
 ! Sequential: updated store and runoff/recharge/ET; ODE: fluxes.
 subroutine pareto(store,rain,pet,cap,shape,perc,net,q,e,d)
 type(dual),intent(in)::store,rain,pet,cap,shape,perc
 logical,intent(in)::net
 type(dual),intent(out)::q,e,d
 type(dual)::s,def,nu,inter,retain
 s=cl(store/cap)
 def=c(1._dp)-s
 nu=shape/(c(1._dp)+shape)
 inter=c(0._dp)
 if(net)inter=lo(rain,pet)
 if(def%v<trans)then
   retain=def/c(trans)*ex(nu*c(log(trans)))
 else
   retain=ex(nu*lg(def))
 endif
 q=(rain-inter)*(c(1._dp)-retain)
 e=inter+(pet-inter)*(c(1._dp)-pw(def,2._dp))
 d=c(.25_dp)*hi(store,c(0._dp))*lg1(perc*pw(s,4._dp))
 end subroutine
 ! Evaluate near-stream or wetness storage and associated fluxes.
 !
 ! INPUT ARGUMENTS:
 ! store : Storage depth (mm), with optional derivative lanes.
 ! rain : Incoming water depth or rate for the current interval.
 ! pet : Potential evaporation depth or rate.
 ! cap : Storage capacity (mm) or flux scale for this operator.
 ! days : Positive residence time (days).
 ! q : Discharge or runoff output (mm per interval).
 ! e : Evaporation/exchange coefficient according to this operator.
 ! d : Drainage output or derivative vector, as defined by the routine.
 !
 ! OUTPUT ARGUMENTS:
 ! Sequential: updated storage and fluxes; ODE: rate components.
 subroutine zone(store,rain,pet,cap,days,q,e,d)
 type(dual),intent(in)::store,rain,pet,cap,days
 type(dual),intent(out)::q,e,d
 type(dual)::s,inter
 s=cl(store/cap)
 inter=lo(rain,pet)
 q=(rain-inter)*pw(s,2._dp)
 e=inter+(pet-inter)*s*(c(2._dp)-s)
 d=hi(store,c(0._dp))/days
 end subroutine
 ! Compute infiltration/channel excess with stable small-input expansion.
 !
 ! INPUT ARGUMENTS:
 ! w : Available water or numerical integration workspace.
 ! cap : Storage capacity (mm) or flux scale for this operator.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Excess water flux/depth and sensitivities.
 function excess(w,cap) result(q)
 type(dual),intent(in)::w,cap
 type(dual)::q,x
 x=w/cap
 if(x%v<.001_dp)then
   q=w*x*(c(.5_dp)-x/c(6._dp)+pw(x,2._dp)/c(24._dp)-pw(x,3._dp)/c(120._dp))
 else
   q=w+cap*em1(-x)
 endif
 end function
 ! Transfer storage through a sequence of linear routing stages.
 !
 ! INPUT ARGUMENTS:
 ! y : Second numerical operand or state vector.
 ! in : Inflow entering the first cascade stage.
 ! eta : Routing-stage exit fractions.
 ! dy : Output state-derivative vector.
 ! outflow : Collector flow leaving the cascade.
 !
 ! OUTPUT ARGUMENTS:
 ! Stage derivatives and total branch collector flow.
 subroutine cascade(y,in,eta,dy,outflow)
 type(dual),intent(in)::y(:),in
 real(dp),intent(in)::eta(:)
 type(dual),intent(out)::dy(size(y)),outflow
 type(dual)::release(size(y))
 integer::j
 release=y*rate
 dy(1)=in-release(1)
 outflow=c(0._dp)
 do j=1,size(y)
   if(j>1)dy(j)=c(1-eta(j-1))*release(j-1)-release(j)
   outflow=outflow+c(eta(j))*release(j)
 enddo
 end subroutine
 ! Integrate augmented states with embedded DOP853 error control.
 !
 ! INPUT ARGUMENTS:
 ! y : Second numerical operand or state vector.
 ! dt : Integration interval duration (days).
 !
 ! OUTPUT ARGUMENTS:
 ! Updated primal and derivative state at interval end.
 ! Advance a routing cascade exactly under constant and linear inflow.
 !
 ! INPUT ARGUMENTS:
 ! start : Initial stage stores and their native derivatives (mm).
 ! eta   : Fraction of release collected at each stage.
 ! left,right : Inflow at trial start and end (mm/day).
 ! h     : Trial duration (day), held fixed for sensitivities.
 !
 ! OUTPUT ARGUMENTS:
 ! euler,heun : Endpoint stores for constant and linear inflow.
 ! ue,uh : Interval-average collector fluxes (mm/day).
 subroutine route_pair(start,eta,left,right,h,euler,heun,ue,uh)
 type(dual),intent(in)::start(:),left,right
 real(dp),intent(in)::eta(:),h
 type(dual),intent(out)::euler(size(start)),heun(size(start)),ue,uh
 integer,parameter::nk=30,keys(nk)=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, &
       11, 12, 14, 15, 16, 17, 18, 19, 22, 23, &
       24, 25, 26, 27, 28, 29, 30, 31, 33, 34]
 real(dp)::p0(0:size(start)),tail(0:size(start)),pa(size(start)), &
     aa(size(start)),bb(size(start)),pd(size(start),nk), &
     ad(size(start),nk),bd(size(start),nk)
 real(dp)::x,cdf,term,total,v,dv,da,db,surv,sin,base,change, &
     base_d(nk),change_d(nk),se,sh,se_d(nk),sh_d(nk)
 integer::j,k,l,b,nr
 nr=size(start)
 x=h*rate%v
 if(x<=0.or.x>700)error stop 'unsupported routing rate-duration'
 do l=1,L
   if(any(keys==l))cycle
   if(any(getd(start,l)/=0._dp).or.getd(left,l)/=0._dp.or. &
      getd(right,l)/=0._dp.or.getd(rate,l)/=0._dp) &
      error stop 'missing routing dependency'
 enddo
 p0(0)=exp(-x)
 do j=1,nr
   p0(j)=p0(j-1)*x/j
 enddo
 cdf=0
 do j=0,nr
   cdf=cdf+p0(j)
   if(j<x)then
     tail(j)=max(0._dp,1-cdf)
   else
     term=p0(j)*x/(j+1)
     total=term
     do k=j+2,10000
       term=term*x/k
       total=total+term
       if(term<=epsilon(1._dp)*total)exit
     enddo
     tail(j)=total
   endif
 enddo
 do j=0,nr-1
   v=p0(j)
   dv=-v
   if(j>0)dv=p0(j-1)-v
   pa(j+1)=v
   aa(j+1)=h*tail(j)/x
   bb(j+1)=h*(tail(j)-(j+1)*tail(j+1)/x)/x
   da=(h*v-aa(j+1))/x
   db=(aa(j+1)-2*bb(j+1))/x
   pd(j+1,:)=h*dv*extract(rate,keys)
   ad(j+1,:)=h*da*extract(rate,keys)
   bd(j+1,:)=h*db*extract(rate,keys)
 enddo
 change=right%v-left%v
 change_d=extract(right,keys)-extract(left,keys)
 se=h*left%v
 sh=(h/2)*(left%v+right%v)
 se_d=h*extract(left,keys)
 sh_d=(h/2)*(extract(left,keys)+extract(right,keys))
 sin=1
 do j=1,nr
   base=0
   base_d=0
   surv=1
   do k=j,1,-1
     b=j-k+1
     base=base+(surv*pa(b))*start(k)%v
     base_d=base_d+(surv*pd(b,:))*start(k)%v+ &
         (surv*pa(b))*extract(start(k),keys)
     if(k>1)surv=surv*(1-eta(k-1))
   enddo
   base=base+(sin*aa(j))*left%v
   base_d=base_d+(sin*ad(j,:))*left%v+ &
       (sin*aa(j))*extract(left,keys)
   euler(j)=pack_dual(base,keys,base_d)
   heun(j)=pack_dual(base+(sin*bb(j))*change,keys, &
       base_d+(sin*bd(j,:))*change+(sin*bb(j))*change_d)
   se=se+(start(j)%v-euler(j)%v)
   sh=sh+(start(j)%v-heun(j)%v)
   se_d=se_d+(extract(start(j),keys)-extract(euler(j),keys))
   sh_d=sh_d+(extract(start(j),keys)-extract(heun(j),keys))
   sin=sin*(1-eta(j))
 enddo
 ue=pack_dual(se/h,keys,se_d/h)
 uh=pack_dual(sh/h,keys,sh_d/h)
 end subroutine

 ! Integrate non-routing stores with RK2 and both cascades analytically.
 !
 ! INPUT ARGUMENTS:
 ! y : Current augmented state and native sensitivities.
 ! dt : Duration of the forcing segment (day).
 !
 ! OUTPUT ARGUMENTS:
 ! y : Accepted state, with next_h retained for the next segment.
 subroutine integrate(y,dt)
 type(dual),intent(inout)::y(:)
 real(dp),intent(in)::dt
 type(dual)::first(size(y)),second(size(y)),euler(size(y)), &
     heun(size(y)),left(2),right(2),ec(2),hc(2),saved
 real(dp)::t,h,endpoint,squared,err,ratio
 integer::trial,j,k
 integer,parameter::offset_r=14
 t=0
 do trial=1,100000
   endpoint=t+min(next_h,dt-t)
   h=endpoint-t
   if(h<=0)error stop 'RK2-AR step underflow'
   if(pilot)then
     call rates(y,first)
     euler=y+c(h)*first
     call rates(euler,second)
   else
     call rates(y,first,c([0._dp,0._dp]),left)
     euler=y+c(h)*first
     call rates(euler,second,c([0._dp,0._dp]),right)
     call route_pair(y(offset_r+1:offset_r+m),eta9,left(1), &
         right(1),h,euler(offset_r+1:offset_r+m), &
         heun(offset_r+1:offset_r+m),ec(1),hc(1))
     call route_pair(y(offset_r+m+1:ns),eta1,left(2),right(2),h, &
         euler(offset_r+m+1:ns),heun(offset_r+m+1:ns),ec(2),hc(2))
     call rates(y,first,ec)
     euler(:offset_r)=y(:offset_r)+c(h)*first(:offset_r)
     euler(ns+1:)=y(ns+1:)+c(h)*first(ns+1:)
     call rates(y,first,hc)
     saved=euler(offset_r)
     if(offset_r==14)euler(offset_r)=y(offset_r)+c(h)*first(offset_r)
     call rates(euler,second,hc)
     euler(offset_r)=saved
   endif
   squared=0
   do j=1,size(y)
     if(pilot.or.j<=offset_r.or.j>ns) &
         heun(j)=y(j)+c(.5_dp*h)*first(j)+c(.5_dp*h)*second(j)
     ratio=(heun(j)%v-euler(j)%v)/(atol+rtol*abs(heun(j)%v))
     squared=squared+ratio*ratio
     call accumulate_error(heun(j),euler(j),rtol,atol,squared)
   enddo
#ifdef PRIMAL_ONLY
    err=sqrt(squared/size(y))
#else
    err=sqrt(squared/(size(y)*(1+L)))
#endif
   next_h=.2_dp*h
   if(ieee_is_finite(err))then
     if(err==0)then
       next_h=5*h
     else
       next_h=h*min(5._dp,max(.2_dp,.9_dp/sqrt(err)))
     endif
   endif
   if(err<=1)then
     y=heun
     t=endpoint
     if(dt-t<=10*epsilon(1._dp)*dt)return
   endif
 enddo
 error stop 'RK2-AR step limit'
 end subroutine

 end subroutine
end module
