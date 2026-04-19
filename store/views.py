from django.shortcuts import render, get_object_or_404, redirect
from django.db.models import Q
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.utils.decorators import method_decorator
from django.contrib import messages
from django.views import View
from .models import Category, Product, Cart, CartItem, Order, OrderItem
from .recommendation import get_recommendations


# ─── HELPER FUNCTIONS ────────────────────────────────────────────────────────

def get_cart_count(request):
    """Returns cart item count for the logged-in user."""
    if request.user.is_authenticated and not request.user.is_staff:
        cart = Cart.objects.filter(user=request.user).first()
        if cart:
            return cart.get_item_count()
    return 0


# ─── HOME ────────────────────────────────────────────────────────────────────

class HomeView(View):
    """Renders the home page with 6 categories and 8 latest products."""

    def get(self, request):
        categories = Category.objects.all()[:6]
        products   = Product.objects.order_by('-created_at')[:8]
        return render(request, 'store/home.html', {
            'categories': categories,
            'products':   products,
            'cart_count': get_cart_count(request),
        })


# ─── CATEGORIES ──────────────────────────────────────────────────────────────

class CategoryListView(View):
    """Renders the full list of all categories."""

    def get(self, request):
        categories = Category.objects.all()
        return render(request, 'store/category_list.html', {
            'categories': categories,
            'cart_count': get_cart_count(request),
        })


class CategoryProductsView(View):
    """Renders all products belonging to a specific category."""

    def get(self, request, id):
        category = get_object_or_404(Category, id=id)
        products = Product.objects.filter(category=category)
        return render(request, 'store/category_products.html', {
            'category':   category,
            'products':   products,
            'cart_count': get_cart_count(request),
        })


# ─── PRODUCTS ────────────────────────────────────────────────────────────────

class ProductListView(View):
    """Renders all products. Accepts ?q= for keyword search."""

    def get(self, request):
        q        = request.GET.get('q', '').strip()
        products = Product.objects.all()
        if q:
            products = products.filter(
                Q(name__icontains=q) |
                Q(description__icontains=q) |
                Q(tags__icontains=q)
            )
        return render(request, 'store/product_list.html', {
            'products':   products,
            'query':      q,
            'cart_count': get_cart_count(request),
        })


class ProductDetailView(View):
    """
    Renders product detail page with K-Means clustering recommendations.
    Uses the recommendation engine to find similar products in the same cluster.
    """

    def get(self, request, product_id):
        product   = get_object_or_404(Product, id=product_id)
        tags_list = [t.strip() for t in product.tags.split(',')] if product.tags else []

        recommended = get_recommendations(product, count=4)

        return render(request, 'store/product_detail.html', {
            'product':              product,
            'tags_list':            tags_list,
            'recommended_products': recommended,
            'cart_count':           get_cart_count(request),
        })


# ─── CART ────────────────────────────────────────────────────────────────────

@method_decorator(login_required(login_url='login'), name='dispatch')
class AddToCartView(View):
    """
    Adds a product to the user's cart.
    If the product already exists in the cart, increments quantity by 1.
    Otherwise creates a new CartItem with quantity=1.
    """

    def get(self, request, product_id):
        product    = get_object_or_404(Product, id=product_id)
        cart, _    = Cart.objects.get_or_create(user=request.user)
        item, created = CartItem.objects.get_or_create(cart=cart, product=product)
        if not created:
            item.quantity += 1
            item.save()
        messages.success(request, f'"{product.name}" added to cart!')
        return redirect('product_detail', product_id=product_id)


@method_decorator(login_required(login_url='login'), name='dispatch')
class ViewCartView(View):
    """Renders the cart page showing all items, quantities, subtotals and total."""

    def get(self, request):
        cart, _ = Cart.objects.get_or_create(user=request.user)
        return render(request, 'store/cart.html', {
            'cart':       cart,
            'cart_count': get_cart_count(request),
        })


@method_decorator(login_required(login_url='login'), name='dispatch')
class UpdateCartView(View):
    """
    Handles cart item quantity changes.
    action=increase  → quantity + 1
    action=decrease  → quantity - 1, deletes item if quantity reaches 0
    action=remove    → deletes item immediately
    """

    def post(self, request, item_id):
        item   = get_object_or_404(CartItem, id=item_id, cart__user=request.user)
        action = request.POST.get('action')

        if action == 'increase':
            item.quantity += 1
            item.save()
        elif action == 'decrease':
            if item.quantity > 1:
                item.quantity -= 1
                item.save()
            else:
                item.delete()
        elif action == 'remove':
            item.delete()

        return redirect('view_cart')


@method_decorator(login_required(login_url='login'), name='dispatch')
class RemoveFromCartView(View):
    """Removes a single CartItem from the user's cart."""

    def post(self, request, item_id):
        item = get_object_or_404(CartItem, id=item_id, cart__user=request.user)
        item.delete()
        messages.success(request, 'Item removed from cart.')
        return redirect('view_cart')


# ─── CHECKOUT ────────────────────────────────────────────────────────────────

@method_decorator(login_required(login_url='login'), name='dispatch')
class CheckoutView(View):
    """
    Cart checkout flow.
    GET  → shows checkout form with cart summary.
    POST → validates fields, creates Order and OrderItems, clears cart,
           redirects to order success page.
    """

    def get(self, request):
        cart = Cart.objects.filter(user=request.user).first()
        if not cart or cart.items.count() == 0:
            messages.error(request, 'Your cart is empty.')
            return redirect('view_cart')
        return render(request, 'store/checkout.html', {
            'cart':       cart,
            'cart_count': get_cart_count(request),
        })

    def post(self, request):
        cart = Cart.objects.filter(user=request.user).first()
        if not cart or cart.items.count() == 0:
            messages.error(request, 'Your cart is empty.')
            return redirect('view_cart')

        full_name = request.POST.get('full_name', '').strip()
        phone     = request.POST.get('phone', '').strip()
        address   = request.POST.get('address', '').strip()

        if not all([full_name, phone, address]):
            return render(request, 'store/checkout.html', {
                'cart':       cart,
                'cart_count': get_cart_count(request),
                'error':      'Please fill in all fields.',
            })

        # Create Order record
        order = Order.objects.create(
            user      = request.user,
            full_name = full_name,
            phone     = phone,
            address   = address,
            total     = cart.get_total(),
        )

        # Create OrderItem for each CartItem (price snapshot)
        for item in cart.items.all():
            OrderItem.objects.create(
                order    = order,
                product  = item.product,
                quantity = item.quantity,
                price    = item.product.price,
            )

        # Clear the cart
        cart.items.all().delete()

        return redirect('order_success', order_id=order.id)


@method_decorator(login_required(login_url='login'), name='dispatch')
class BuyNowCheckoutView(View):
    """
    Direct Buy Now checkout — single product, bypasses cart.
    GET  → shows quick checkout form with product summary.
    POST → validates fields, creates Order with single OrderItem,
           redirects to order success page.
    """

    def get(self, request, product_id):
        product = get_object_or_404(Product, id=product_id)
        return render(request, 'store/checkout_single.html', {
            'product':    product,
            'cart_count': get_cart_count(request),
        })

    def post(self, request, product_id):
        product   = get_object_or_404(Product, id=product_id)
        full_name = request.POST.get('full_name', '').strip()
        phone     = request.POST.get('phone', '').strip()
        address   = request.POST.get('address', '').strip()

        if not all([full_name, phone, address]):
            return render(request, 'store/checkout_single.html', {
                'product':    product,
                'cart_count': get_cart_count(request),
                'error':      'Please fill in all fields.',
            })

        # Create Order and single OrderItem
        order = Order.objects.create(
            user      = request.user,
            full_name = full_name,
            phone     = phone,
            address   = address,
            total     = product.price,
        )
        OrderItem.objects.create(
            order    = order,
            product  = product,
            quantity = 1,
            price    = product.price,
        )

        return redirect('order_success', order_id=order.id)


@method_decorator(login_required(login_url='login'), name='dispatch')
class OrderSuccessView(View):
    """Renders the order success page showing order details and items."""

    def get(self, request, order_id):
        order = get_object_or_404(Order, id=order_id, user=request.user)
        return render(request, 'store/order_success.html', {
            'order':      order,
            'cart_count': get_cart_count(request),
        })


@method_decorator(login_required(login_url='login'), name='dispatch')
class OrderHistoryView(View):
    """Renders the order history page showing all past orders for the user."""

    def get(self, request):
        orders = Order.objects.filter(user=request.user).order_by('-created_at')
        return render(request, 'store/order_history.html', {
            'orders':     orders,
            'cart_count': get_cart_count(request),
        })


# ─── AUTH ────────────────────────────────────────────────────────────────────

class RegisterView(View):
    """
    User registration.
    GET  → shows register form.
    POST → validates username uniqueness, creates user, redirects to login.
    """

    def get(self, request):
        return render(request, 'store/register.html')

    def post(self, request):
        username = request.POST['username']
        email    = request.POST['email']
        password = request.POST['password']

        if User.objects.filter(username=username).exists():
            return render(request, 'store/register.html', {
                'error': 'Username already taken. Please choose another.'
            })

        User.objects.create_user(username=username, email=email, password=password)
        return redirect('login')


class LoginView(View):
    """
    User login.
    GET  → shows login form.
    POST → authenticates user, blocks staff from user panel,
           creates session and redirects to home.
    """

    def get(self, request):
        return render(request, 'store/login.html')

    def post(self, request):
        username = request.POST['username']
        password = request.POST['password']
        user     = authenticate(request, username=username, password=password)

        if user is not None:
            if user.is_staff:
                return render(request, 'store/login.html', {
                    'error': 'Admins must use the admin panel.'
                })
            login(request, user)
            return redirect('home')

        return render(request, 'store/login.html', {
            'error': 'Invalid username or password.'
        })


class LogoutView(View):
    """Logs out the user and redirects to home page."""

    def get(self, request):
        logout(request)
        return redirect('home')