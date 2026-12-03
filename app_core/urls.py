app_name = 'app_core'

from django.urls import path
from . import views 


app_name = 'app_core'

urlpatterns = [
    path('', views.home, name='home'),
    path('analise-csv/', views.analise_csv, name='analise_csv'),
    path('exportar-csv/<str:modelo>/', views.exportar_csv, name='exportar_csv'),
]