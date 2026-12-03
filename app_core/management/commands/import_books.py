import pandas as pd
from django.core.management.base import BaseCommand, CommandError
from app_core.models import Avaliacao

REQUIRED_COLUMNS = {
    'id_evaluation',
    'title',
    'price',
    'user_id',
    'profile_name',
    'review_helpfulness',
    'review_score',
    'review_time',
    'review_summary',
    'review_text',
}


class Command(BaseCommand):
    help = 'Valida e importa avaliações de livros da Amazon a partir de um arquivo CSV'

    def add_arguments(self, parser):
        parser.add_argument('caminho_csv', type=str, help='O caminho para o arquivo CSV')

    def handle(self, *args, **kwargs):
        caminho_csv = kwargs['caminho_csv']
        try:
            df = pd.read_csv(caminho_csv)
        except Exception as exc:
            raise CommandError(f'Erro ao ler o CSV: {exc}')

        df.columns = [c.strip() for c in df.columns]
        faltantes = REQUIRED_COLUMNS - set(df.columns)
        if faltantes:
            raise CommandError(
                f"CSV inválido. Colunas ausentes: {', '.join(sorted(faltantes))}"
            )

        # Mantém apenas as colunas do modelo e converte NaN em None para o banco
        df = df[list(REQUIRED_COLUMNS)].where(pd.notnull(df), None)

        objetos = [Avaliacao(**row) for row in df.to_dict(orient='records')]
        Avaliacao.objects.bulk_create(objetos, batch_size=1000)

        self.stdout.write(
            self.style.SUCCESS(f'{len(objetos)} avaliações importadas com sucesso!')
        )